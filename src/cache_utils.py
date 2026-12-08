
import os
import pickle


def load_cache(cache_path):
    """Load a previously saved index, if available."""
    if os.path.exists(cache_path):
        print(f"Loading saved index: {cache_path}")

        with open(cache_path, "rb") as file:
            return pickle.load(file)

    return None


def save_cache(cache_path, data):
    """Save an index so it can be reused later."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    print(f"Saving index: {cache_path}")

    with open(cache_path, "wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)

    print("Index saved successfully!")
