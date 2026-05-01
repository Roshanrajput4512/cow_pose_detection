import time
import random
import hashlib
from PIL import Image

# This class mocks a PyTorch-based ML breed classifier.
# When a real `.pt` file is ready, replace `self._mock_predict` with the real model inference.

INDIAN_BREEDS = {
    "Malnad gidda Cow": {
        "region": "Karnataka, India",
        "type": "Cow",
        "milk_yield": "1-3 L/day",
        "lifespan": "18-20 years",
        "primary_use": "Dairy (small-scale)"
    },
    "Mehsana Buffalo": {
        "region": "Gujarat, India",
        "type": "Buffalo",
        "milk_yield": "5-8 L/day",
        "lifespan": "15-20 years",
        "primary_use": "Dairy"
    },
    "Rathi Cow": {
        "region": "Rajasthan, India",
        "type": "Cow",
        "milk_yield": "4-8 L/day",
        "lifespan": "15-18 years",
        "primary_use": "Dairy & Draft"
    },
    "Gir Cow": {
        "region": "Gujarat, India",
        "type": "Cow",
        "milk_yield": "10-15 L/day",
        "lifespan": "12-15 years",
        "primary_use": "Dairy"
    },
    "Murrah Buffalo": {
        "region": "Haryana, India",
        "type": "Buffalo",
        "milk_yield": "10-16 L/day",
        "lifespan": "15-20 years",
        "primary_use": "Dairy"
    }
}

class BreedClassifier:
    def __init__(self, model_path=None):
        self.model_path = model_path
        # Initialize your real ML model here:
        # self.model = torch.load(model_path)
        pass

    def infer(self, image_path: str):
        start_time = time.time()

        # Simulated computation delay for realistic UX
        time.sleep(0.6) 

        # We compute a hash of the image path or bytes to deterministically 
        # return a pseudo-random result so the same image gives the same breed.
        with open(image_path, "rb") as f:
            img_bytes = f.read()
            hash_val = int(hashlib.md5(img_bytes).hexdigest(), 16)
        
        random.seed(hash_val)

        # Pick 3 random distinct breeds
        keys = list(INDIAN_BREEDS.keys())
        top_3_keys = random.sample(keys, 3)

        # Generate realistic random confidences that sum to < 100
        conf1 = round(random.uniform(15.0, 30.0), 1)
        conf2 = round(random.uniform(5.0, conf1 - 1.0), 1)
        conf3 = round(random.uniform(1.0, conf2 - 1.0), 1)

        top_predictions = [
            {"id": 1, "breed": top_3_keys[0], "confidence": conf1},
            {"id": 2, "breed": top_3_keys[1], "confidence": conf2},
            {"id": 3, "breed": top_3_keys[2], "confidence": conf3},
        ]

        # Top prediction details
        top_breed = top_3_keys[0]
        breed_details = INDIAN_BREEDS[top_breed]

        end_time = time.time()
        inference_time_ms = round((end_time - start_time) * 1000, 2)

        return {
            "top_predictions": top_predictions,
            "breed_details": breed_details,
            "inference_time_ms": inference_time_ms
        }
