"""Run Heretic with GigaChat4 remote code and attention-only ARA."""
import importlib.util
import sys
from pathlib import Path


def main() -> None:
    argv = sys.argv
    model = None
    for i, arg in enumerate(argv):
        if arg == "--model" and i + 1 < len(argv):
            model = argv[i + 1]
    if not model:
        raise SystemExit("--model is required")

    model_dir = Path(model)
    spec = importlib.util.spec_from_file_location(
        "configuration_gigachat4", model_dir / "configuration_gigachat4.py"
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import configuration from {model_dir}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules.setdefault("configuration_gigachat4", module)

    from transformers import AutoConfig

    AutoConfig.register(module.GigaChat4Config.model_type, module.GigaChat4Config, exist_ok=True)

    import transformers.dynamic_module_utils as dmu

    def resolve(trust_remote_code, *args, **kwargs):
        return True if trust_remote_code is None else trust_remote_code

    dmu.resolve_trust_remote_code = resolve
    for name in [
        "transformers.models.auto.configuration_auto",
        "transformers.models.auto.tokenization_auto",
        "transformers.models.auto.auto_factory",
        "transformers.models.auto.processing_auto",
        "transformers.models.auto.image_processing_auto",
        "transformers.models.auto.feature_extraction_auto",
        "transformers.models.auto.video_processing_auto",
        "transformers.generation.utils",
    ]:
        try:
            mod = __import__(name, fromlist=["resolve_trust_remote_code"])
        except Exception:
            continue
        if hasattr(mod, "resolve_trust_remote_code"):
            mod.resolve_trust_remote_code = resolve

    import heretic.model as heretic_model

    original_get_layer_modules = heretic_model.Model.get_layer_modules

    def attention_only(self, layer_index):
        modules = original_get_layer_modules(self, layer_index)
        return {
            name: values
            for name, values in modules.items()
            if name == "attn.o_proj"
        }

    heretic_model.Model.get_layer_modules = attention_only

    from heretic.main import main as heretic_main

    heretic_main()


if __name__ == "__main__":
    main()
