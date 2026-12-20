"""Verify the pinned NLI checkpoint using real, local CPU inference."""
from detectors.entailment import backend_name, predict


def main():
    claim = "The dog is running."
    outputs = predict(["A dog is running through the park.", "There is no dog."], claim)
    if len(outputs) != 2:
        raise RuntimeError("Run with HD_NLI_MODE=required and the model installed or accessible.")
    predictions = [max(row, key=row.get) for row in outputs]
    if predictions != ["entailment", "contradiction"]:
        raise RuntimeError(f"Unexpected entailment classifications: {predictions}")
    print(backend_name(), predictions)


if __name__ == "__main__":
    main()
