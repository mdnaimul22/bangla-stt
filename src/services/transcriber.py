from __future__ import annotations

import asyncio
import time
import uuid

from src.config import (
    Settings,
    delete,
    ensure_dir,
    exists,
    get_abs_path,
    setup_logger,
    write_bytes,
)

import numpy as np
from pydantic import BaseModel
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, Pipeline, pipeline
import whisper

from src.apps.system import UserTier, get_system_manager
from src.helpers import AppError
from src.helpers.audio import (
    apply_noise_reduction,
    decode_audio_bytes,
    merge_chunk_texts,
    save_pcm_wav,
    split_audio_on_silence,
)
from src.schema.transcription import TranscriptionResponse

logger = setup_logger(Settings.LOG_DIR / "service.log", name="whisper.services.transcriber")

STANDARD_WHISPER_MODELS = {"tiny", "base", "small", "medium", "large", "turbo"}
_SILENCE_RMS_FLOOR = 0.002


class _HfInferenceOutput(BaseModel):
    text: str = ""


class TranscriberService:
    def __init__(self) -> None:
        self._hf_pipeline: Pipeline | None = None
        self._whisper_model: whisper.Whisper | None = None
        self._current_model_name: str = ""
        self._current_model_type: str = ""
        self._current_model_path: str = ""
        self._hf_supports_language: dict[str, bool] = {}
        self._device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._torch_dtype: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    @property
    def loaded_model_name(self) -> str | None:
        return self._current_model_name or None

    @property
    def loaded_model_path(self) -> str | None:
        return self._current_model_path or None

    @property
    def device_name(self) -> str:
        return self._device

    def is_hf_model(self, model_name: str) -> bool:
        clean = model_name.strip()
        if "/" in clean:
            return True
        if clean.lower() in STANDARD_WHISPER_MODELS:
            return False
        return False

    def _resolve_cache_dir(self, sub_dir: str) -> str:
        rel_path = f"{Settings.RAW_MODEL_DIR.rstrip('/')}/{sub_dir}"
        ensure_dir(rel_path)
        return get_abs_path(rel_path)

    def _release_loaded_model(self) -> None:
        self._hf_pipeline = None
        self._whisper_model = None
        self._current_model_name = ""
        self._current_model_type = ""
        self._current_model_path = ""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _build_hf_pipeline(self, model_name: str, cache_dir: str, local_files_only: bool) -> Pipeline:
        hf_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_name,
            dtype=self._torch_dtype,
            low_cpu_mem_usage=True,
            device_map=self._device,
            attn_implementation="sdpa",
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        hf_model.config.use_cache = True
        if hf_model.generation_config is not None:
            hf_model.generation_config.use_cache = True
            gen_dict = hf_model.generation_config.to_dict()
        else:
            gen_dict = {}
        self._hf_supports_language[model_name] = "lang_to_id" in gen_dict
        processor = AutoProcessor.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return pipeline(
            "automatic-speech-recognition",
            model=hf_model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
        )

    def _load_hf_cached(self, model_name: str, cache_dir: str) -> Pipeline:
        try:
            return self._build_hf_pipeline(model_name, cache_dir, local_files_only=True)
        except OSError:
            logger.info(f"Model '{model_name}' not in local cache '{cache_dir}'. Downloading once...")
            return self._build_hf_pipeline(model_name, cache_dir, local_files_only=False)

    def load_model_sync(self, model_name: str) -> None:
        is_loaded = self._hf_pipeline is not None or self._whisper_model is not None
        if is_loaded and self._current_model_name == model_name:
            return

        if is_loaded:
            self._release_loaded_model()

        if self.is_hf_model(model_name):
            cache_dir = self._resolve_cache_dir("hf")
            logger.info(f"Loading model '{model_name}' from '{cache_dir}' on device '{self._device}'")
            self._hf_pipeline = self._load_hf_cached(model_name, cache_dir)
            self._current_model_type = "hf"
            self._current_model_path = cache_dir
        else:
            cache_dir = self._resolve_cache_dir("whisper")
            logger.info(f"Loading model '{model_name}' from '{cache_dir}' on device '{self._device}'")
            self._whisper_model = whisper.load_model(
                name=model_name,
                device="cuda" if torch.cuda.is_available() else "cpu",
                download_root=cache_dir,
            )
            self._current_model_type = "whisper"
            self._current_model_path = cache_dir

        self._current_model_name = model_name
        logger.info(f"Successfully loaded model '{model_name}' ({self._current_model_type}) from '{self._current_model_path}'")

    async def ensure_model_loaded(self, model_name: str) -> None:
        is_loaded = self._hf_pipeline is not None or self._whisper_model is not None
        if is_loaded and self._current_model_name == model_name:
            return
        await asyncio.to_thread(self.load_model_sync, model_name)

    def _run_hf_chunk(
        self, hf_pipe: Pipeline, chunk: np.ndarray,
        model_name: str, language: str | None,
    ) -> str:
        if len(chunk) == 0 or float(np.sqrt(np.mean(chunk * chunk))) < _SILENCE_RMS_FLOOR:
            return ""
        if language and self._hf_supports_language.get(model_name, False):
            res = hf_pipe(chunk, generate_kwargs={"language": language})
            return _HfInferenceOutput.model_validate(res).text.strip()
        res = hf_pipe(chunk)
        return _HfInferenceOutput.model_validate(res).text.strip()

    def _execute_hf_inference(self, audio_input: np.ndarray, model_name: str, language: str | None) -> str:
        hf_pipe = self._hf_pipeline
        if hf_pipe is None:
            raise AppError("Loaded model is not a Hugging Face Pipeline")

        chunks = split_audio_on_silence(audio_input, sample_rate=16000, max_chunk_sec=Settings.MAX_CHUNK_SECONDS)
        if len(chunks) > 1:
            logger.info(f"Long audio ({len(audio_input) / 16000:.1f}s) split into {len(chunks)} chunks")

        parts: list[tuple[str, bool]] = []
        with torch.inference_mode():
            for chunk_audio, has_overlap in chunks:
                chunk_text = self._run_hf_chunk(hf_pipe, chunk_audio, model_name, language)
                parts.append((chunk_text, has_overlap))
        return merge_chunk_texts(parts)

    def _execute_whisper_inference(self, wav_path: str, language: str | None) -> tuple[str, str]:
        whisper_model = self._whisper_model
        if whisper_model is None:
            raise AppError("Loaded model is not a Whisper model")

        with torch.inference_mode():
            use_fp16 = torch.cuda.is_available() and str(whisper_model.device).startswith("cuda")
            kwargs: dict[str, bool | str] = {"fp16": use_fp16}
            if language:
                kwargs["language"] = language

            result = whisper_model.transcribe(wav_path, **kwargs)
            text = str(result.get("text", "")).strip()
            detected_lang = str(result.get("language", language or "")).strip()
            return text, detected_lang

    async def _prepare_audio(self, audio_bytes: bytes, abs_path: str, apply_nr: bool) -> np.ndarray:
        raw_audio = await asyncio.to_thread(decode_audio_bytes, audio_bytes, abs_path)
        if not apply_nr:
            return raw_audio
        processed = await asyncio.to_thread(apply_noise_reduction, raw_audio, 16000)
        if self._current_model_type != "hf":
            await asyncio.to_thread(save_pcm_wav, processed, abs_path, 16000)
        return processed

    async def _run_inference(
        self,
        processed_audio: np.ndarray,
        abs_path: str,
        target_model: str,
        target_lang: str | None,
    ) -> tuple[str, str]:
        if self._current_model_type == "hf":
            text = await asyncio.to_thread(self._execute_hf_inference, processed_audio, target_model, target_lang)
            return text, target_lang or "bn"
        text, detected_lang = await asyncio.to_thread(self._execute_whisper_inference, abs_path, target_lang)
        return text, detected_lang or target_lang or "en"

    async def transcribe(
        self,
        audio_bytes: bytes,
        model_name: str | None = None,
        language: str | None = None,
        noise_reduction: bool | None = None,
    ) -> TranscriptionResponse:
        start_time = time.perf_counter()
        target_model = (model_name or Settings.DEFAULT_MODEL).strip()
        raw_lang = (language or Settings.DEFAULT_LANGUAGE).strip().lower()
        target_lang = None if not raw_lang or raw_lang == "auto" else raw_lang
        apply_nr = Settings.NOISE_REDUCTION_DEFAULT if noise_reduction is None else noise_reduction

        system_manager = get_system_manager()
        permit = await system_manager.acquire_resource_permit(
            workload_type="ml",
            job_id=f"stt_{uuid.uuid4().hex[:12]}",
            user_tier=UserTier.PREMIUM,
            timeout=60.0,
        )

        ensure_dir("data/tmp")
        temp_rel = f"data/tmp/{uuid.uuid4().hex}.wav"
        write_bytes(temp_rel, audio_bytes)
        abs_path = get_abs_path(temp_rel)

        try:
            await self.ensure_model_loaded(target_model)
            processed_audio = await self._prepare_audio(audio_bytes, abs_path, apply_nr)
            text, final_lang = await self._run_inference(processed_audio, abs_path, target_model, target_lang)
            if permit.gpu_enabled:
                system_manager.record_device_success(f"cuda:{permit.gpu_device_id}")
            return TranscriptionResponse(
                text=text.strip(),
                language=final_lang,
                model=target_model,
                noise_reduction=apply_nr,
                duration_seconds=round(time.perf_counter() - start_time, 3),
            )
        except Exception as exc:
            if permit.gpu_enabled and "cuda" in str(exc).lower():
                system_manager.record_device_failure(f"cuda:{permit.gpu_device_id}", reason=str(exc))
            raise
        finally:
            system_manager.release_resource_permit(permit)
            if exists(temp_rel):
                try:
                    delete(temp_rel)
                except Exception as e:
                    logger.warning(f"Could not purge temporary audio file: {e}")


transcriber_service = TranscriberService()
