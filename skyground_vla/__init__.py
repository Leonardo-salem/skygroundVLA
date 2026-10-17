import os

# Model weights go to the data volume, not ~/.cache. Must run before huggingface_hub is imported.
os.environ.setdefault(
    "HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "hf")
)

# Hub revisions behind every reported number.
REVISIONS = {
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}
