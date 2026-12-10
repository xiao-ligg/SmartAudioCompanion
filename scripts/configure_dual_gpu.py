"""Print the Linux dual-GPU engine catalog. Redirect to data/tts_engines.local.yaml."""

from pathlib import Path

import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    catalog = yaml.safe_load((root / "data/tts_engines.yaml").read_text(encoding="utf8"))
    engines = {k: catalog["engines"][k] for k in ("qwen_cloud", "qwen_cloud_plus", "fish_s2", "indextts25")}
    engines["fish_s2"]["name"] = "Fish Audio S2 Pro（Q8_0）· 行内标签"
    workers = {k: catalog["workers"][k] for k in ("fish", "indextts")}
    base = "{project}/runtime/deploy"
    models = base + "/models"
    workers["fish"]["launch"].update(
        cmd=[base + "/s2cpp/build/s2", "--model", models + "/s2-pro-gguf/s2-pro-q8_0.gguf",
             "--tokenizer", models + "/s2-pro-gguf/tokenizer.json", "--cuda", "0", "--server",
             "--host", "127.0.0.1", "--port", "3030"],
        env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"},
    )
    workers["indextts"]["launch"].update(
        cmd=[base + "/index-env/bin/python", "{project}/tts_workers/indextts_worker.py",
             "--port", "9102", "--model-dir", models + "/IndexTTS-2.5", "--fp32"],
        cwd=base + "/index-tts",
        env={"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "1",
             "PYTHONPATH": base + "/index-tts"},
        startup_timeout_s=420,
    )
    print(yaml.safe_dump({"workers": workers, "engines": engines}, allow_unicode=True, sort_keys=False))


if __name__ == "__main__":
    main()
