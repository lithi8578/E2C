"""Unit tests for Phase 5 model registry and model path resolution."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from e2c.models import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_KEY,
    DEFAULT_MODEL_NAME,
    MODEL_REGISTRY,
    resolve_model_path,
)


class TestModelRegistry(unittest.TestCase):
    def test_default_is_qwen3_06b(self) -> None:
        self.assertEqual(DEFAULT_MODEL_KEY, "qwen3-0.6b")
        self.assertEqual(DEFAULT_MODEL_NAME, "Qwen3-0.6B-Q4_K_M.gguf")
        self.assertEqual(DEFAULT_MODEL.repo_id, "unsloth/Qwen3-0.6B-GGUF")
        self.assertIn("qwen2.5-0.5b", MODEL_REGISTRY)

    def test_no_model_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / DEFAULT_MODEL_NAME).write_bytes(b"fake")
            path, notice = resolve_model_path(None, no_model=True, search_dirs=[d])
            self.assertIsNone(path)
            self.assertIsNone(notice)

    def test_auto_discovers_default_model_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            default_file = d / DEFAULT_MODEL_NAME
            fallback_file = d / MODEL_REGISTRY["qwen2.5-0.5b"].filename
            default_file.write_bytes(b"qwen3")
            fallback_file.write_bytes(b"qwen25")

            path, notice = resolve_model_path(None, env_model="", search_dirs=[d])
            self.assertEqual(path, str(default_file))
            self.assertIsNone(notice)

    def test_graceful_fallback_to_existing_registered_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fallback_file = d / MODEL_REGISTRY["qwen2.5-0.5b"].filename
            fallback_file.write_bytes(b"qwen25")

            path, notice = resolve_model_path(None, env_model="", search_dirs=[d])
            self.assertEqual(path, str(fallback_file))
            self.assertIsNotNone(notice)
            assert notice is not None
            self.assertIn(DEFAULT_MODEL_NAME, notice)
            self.assertIn(fallback_file.name, notice)

    def test_explicit_preset_key_resolution_and_missing_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            q25 = d / MODEL_REGISTRY["qwen2.5-0.5b"].filename
            q25.write_bytes(b"qwen25")

            path, notice = resolve_model_path("qwen2.5-0.5b", search_dirs=[d])
            self.assertEqual(path, str(q25))
            self.assertIsNone(notice)

            with self.assertRaises(FileNotFoundError) as ctx:
                resolve_model_path("qwen3-0.6b", search_dirs=[d])
            self.assertIn("Qwen3-0.6B-Q4_K_M.gguf", str(ctx.exception))

    def test_explicit_file_path_and_env_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            custom = d / "custom.gguf"
            custom.write_bytes(b"custom")

            path, notice = resolve_model_path(str(custom), search_dirs=[])
            self.assertEqual(path, str(custom))
            self.assertIsNone(notice)

            env_path, env_notice = resolve_model_path(None, env_model=str(custom), search_dirs=[])
            self.assertEqual(env_path, str(custom))
            self.assertIsNone(env_notice)


if __name__ == "__main__":
    unittest.main()
