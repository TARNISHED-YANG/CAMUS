import io
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import app as web


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(web, "DATA_ROOT", self.root),
            patch.object(web, "CATE_JSON", self.root / "category.json"),
            patch.object(web, "DF_PRO_JSON", self.root / "dataset.json"),
            patch.object(web, "FEATURED_IMAGE_PATHS", [str(self.root / "sample.jpg")]),
            patch.object(web, "_sd_pipe", None),
            patch.object(web, "_sd_module", None),
            patch.object(web, "_sd_lora_loaded", False),
            patch.object(web.app.logger, "exception"),
        ]
        for p in self.patches:
            p.start()
        self.clear_caches()
        self.client = web.app.test_client()

    def tearDown(self):
        self.clear_caches()
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def clear_caches(self):
        for fn in (web._categories, web._dataset_entries, web._metadata_by_path):
            fn.cache_clear()

    def write_json(self, path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_missing_data_returns_json_and_other_sections_work(self):
        for url in ("/api/categories", "/api/dataset/overview"):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 503)
            self.assertFalse(response.json["ok"])
            self.assertIn(str(self.root), response.json["detail"])
        self.assertEqual(self.client.get("/api/system/status").status_code, 200)
        self.assertEqual(self.client.get("/api/dataset/featured").json["items"], [])

    def test_invalid_data_is_json_error(self):
        web.CATE_JSON.write_text("{broken", encoding="utf-8")
        response = self.client.get("/api/categories")
        self.assertEqual(response.status_code, 500)
        self.assertFalse(response.json["ok"])
        self.write_json(web.CATE_JSON, {"nature": "forest"})
        self.assertEqual(self.client.get("/api/categories").status_code, 500)

    def test_valid_categories_overview_and_legacy_image_path(self):
        self.write_json(web.CATE_JSON, {"nature": ["forest"]})
        self.write_json(web.DF_PRO_JSON, [{"path": "/mnt/data/old/sample.jpg",
            "top_cat": "nature", "sub_cat": "forest", "caption": "trees"}])
        (self.root / "sample.jpg").write_bytes(b"image-fixture")
        self.assertEqual(self.client.get("/api/categories").json["sub_count"], 1)
        self.assertEqual(self.client.get("/api/dataset/overview").json["summary"]["dataset_items"], 1)
        self.assertEqual(self.client.get("/api/dataset/featured").json["items"][0]["caption"], "trees")
        response = self.client.get("/media/featured/0")
        self.assertEqual(response.data, b"image-fixture")
        response.close()
        self.assertEqual(web._safe_resolve_dataset_path("sample.jpg"), self.root / "sample.jpg")
        self.assertIsNone(web._safe_resolve_dataset_path(Path(web.__file__)))

    def test_featured_images_do_not_require_metadata(self):
        (self.root / "sample.jpg").write_bytes(b"image-fixture")
        response = self.client.get("/api/dataset/featured")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["items"][0]["filename"], "sample.jpg")

    def test_featured_does_not_probe_all_dataset_files(self):
        (self.root / "sample.jpg").write_bytes(b"image-fixture")
        entries = [{"path": f"/mnt/old/unavailable/{i}.jpg"} for i in range(10000)]
        entries.append({"path": "/mnt/old/sample.jpg", "caption": "selected caption"})
        self.write_json(web.DF_PRO_JSON, entries)
        with patch.object(web, "_safe_resolve_dataset_path", wraps=web._safe_resolve_dataset_path) as resolve:
            response = self.client.get("/api/dataset/featured")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["items"][0]["caption"], "selected caption")
        # One whitelist entry: only its local file is checked, twice at most.
        self.assertLessEqual(resolve.call_count, 2)
        for call in resolve.call_args_list:
            self.assertEqual(call.args[0], str(self.root / "sample.jpg"))

    def test_oversized_upload_and_http_errors_return_json(self):
        with patch.dict(web.app.config, {"MAX_CONTENT_LENGTH": 512}):
            response = self.client.post("/api/reward/score", data={
                "image": (io.BytesIO(b"x" * 1024), "large.png")})
        self.assertEqual(response.status_code, 413)
        self.assertFalse(response.json["ok"])
        self.assertEqual(self.client.get("/api/not-found").status_code, 404)
        self.assertFalse(self.client.get("/api/not-found").json["ok"])
        self.assertEqual(self.client.get("/api/reward/score").status_code, 405)

    def test_category_failure_during_score_is_json(self):
        response = self.client.post("/api/reward/score", data={
            "image": (io.BytesIO(b"x"), "sample.png"),
            "top_cat": "nature", "sub_cat": "forest"})
        self.assertEqual(response.status_code, 503)
        self.assertFalse(response.json["ok"])

    def test_generation_input_validation(self):
        for payload in ([1], "text", {}, {"prompt": "x" * 2001}, {"prompt": "forest", "mode": "bad"}):
            response = self.client.post("/api/sd35/generate", json=payload)
            self.assertEqual(response.status_code, 400)
            self.assertFalse(response.json["ok"])

    def test_model_modes_import_only_selected_module(self):
        for base_only, name in ((True, "SD35_m"), (False, "SD35_m_RL")):
            module = Mock()
            (self.root / "adapter_config.json").write_text("{}")
            with patch.object(web, "DEBUG", base_only), \
                 patch.object(web, "SD_BASE_MODEL", self.root), \
                 patch.object(web, "SD_LORA_DIR", self.root), \
                 patch.object(web, "_sd_pipe", None), \
                 patch.object(web.importlib, "import_module", return_value=module) as loader:
                loaded, pipe = web._get_sd_pipeline()
                loader.assert_called_once_with(name)
                self.assertIs(loaded, module)
                expected = module.load_pipeline if base_only else module.load_pipeline_rl
                self.assertIs(pipe, expected.return_value)

    def test_generation_uses_active_module_and_persists_image(self):
        image = Mock()
        module = SimpleNamespace(generate_image=Mock(return_value=image))
        with patch.object(web, "_get_sd_pipeline", return_value=(module, object())), \
             patch.object(web, "GENERATED_ROOT", self.root):
            response = self.client.post("/api/sd35/generate", json={"prompt": "a forest"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["steps"], web.SD_STEPS)
        self.assertEqual(module.generate_image.call_args.kwargs["gen_cfg"]["device"], web.SD_DEVICE)
        image.save.assert_called_once()

    def test_comparison_modes_apply_style_with_same_seed_and_parameters(self):
        module = SimpleNamespace(generate_image=Mock(return_value=Mock()))
        pipe = MagicMock()
        with patch.object(web, "_get_sd_pipeline", return_value=(module, pipe)) as loader, \
             patch.object(web, "_sd_lora_loaded", True), \
             patch.object(web, "GENERATED_ROOT", self.root):
            for mode in ("base_sd_only", "lora", "base_sd_only"):
                response = self.client.post("/api/sd35/generate", json={"prompt": "a forest", "mode": mode})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["mode"], mode)
                self.assertEqual(response.json["prompt"], "a forest")
                expected_prompt = f"a forest, {web.SD_PROMPT_SUFFIXES[mode]}"
                self.assertEqual(response.json["effective_prompt"], expected_prompt)
                self.assertEqual(module.generate_image.call_args.kwargs["prompt"], expected_prompt)
                self.assertEqual(response.json["seed"], web.SD_SEED)
                loader.assert_called_with(mode)
        pipe.transformer.disable_adapter.assert_called_with()
        self.assertEqual(pipe.transformer.disable_adapter.call_count, 2)
        self.assertEqual(pipe.transformer.disable_adapter.return_value.__enter__.call_count, 2)
        self.assertEqual(pipe.transformer.disable_adapter.return_value.__exit__.call_count, 2)
        calls = module.generate_image.call_args_list
        self.assertEqual(calls[0].kwargs["gen_cfg"], calls[1].kwargs["gen_cfg"])
        self.assertNotEqual(calls[0].kwargs["prompt"], calls[1].kwargs["prompt"])
        self.assertEqual(calls[0].kwargs, calls[2].kwargs)

    def test_lora_is_attached_once_to_existing_base_pipeline(self):
        base = Mock()
        lora = Mock()
        with patch.object(web, "SD_BASE_MODEL", self.root), \
             patch.object(web.importlib, "import_module", side_effect=[base, lora]):
            _, pipe = web._get_sd_pipeline("base_sd_only")
            self.assertIs(pipe, base.load_pipeline.return_value)
            _, adapted = web._get_sd_pipeline("lora")
            self.assertIs(adapted, pipe)
            self.assertIs(web._get_sd_pipeline("base_sd_only")[1], pipe)
            self.assertIs(web._get_sd_pipeline("lora")[1], pipe)
        base.load_pipeline.assert_called_once()
        lora.attach_lora.assert_called_once_with(pipe, str(web.SD_LORA_DIR), web.SD_DEVICE)
        lora.load_pipeline_rl.assert_not_called()

    def test_base_adapter_is_restored_when_generation_fails(self):
        from unittest.mock import MagicMock
        pipe = MagicMock()
        module = SimpleNamespace(generate_image=Mock(side_effect=RuntimeError("GPU failure")))
        with patch.object(web, "_get_sd_pipeline", return_value=(module, pipe)), \
             patch.object(web, "_sd_lora_loaded", True):
            response = self.client.post("/api/sd35/generate", json={"prompt": "forest", "mode": "base_sd_only"})
        self.assertEqual(response.status_code, 500)
        pipe.transformer.disable_adapter.return_value.__exit__.assert_called_once()

    def test_static_assets_and_live_config(self):
        for url in ("/", "/static/js/app.js", "/static/css/style.css"):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200)
            response.close()
        status = self.client.get("/api/system/status").json
        self.assertEqual(status["generation"]["steps"], web.SD_STEPS)
        self.assertEqual(status["devices"]["sd35"], web.SD_DEVICE)
        self.assertFalse(status["files"]["categories"]["exists"])

    def test_base_generation_runs_without_rl_or_peft(self):
        spec = importlib.util.spec_from_file_location("base_under_test", web.WEB_ROOT / "SD35_m.py")
        module = importlib.util.module_from_spec(spec)
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with patch.dict("sys.modules", {"torch": torch, "diffusers": Mock(), "peft": None,
                                        "SD35_m_RL": None}):
            spec.loader.exec_module(module)
            image = object()
            pipe = Mock(return_value=SimpleNamespace(images=[image]))
            result = module.generate_image(pipe, "forest", {"seed": 42, "steps": 20})
        self.assertIs(result, image)
        self.assertEqual(pipe.call_args.kwargs["num_inference_steps"], 20)
        self.assertEqual(pipe.call_args.kwargs["prompt"], "forest")
        torch.Generator.assert_called_once_with(device="cpu")


if __name__ == "__main__":
    unittest.main()
