import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "farm_insects")
ARCHIVE_PATH = "/Users/amey/Projects/clg/archive.zip"
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
FEATURE_CACHE = os.path.join(OUTPUT_DIR, "features.npz")

IMG_SIZE = (128, 128)
RANDOM_SEED = 42
TEST_SPLIT = 0.2
N_PCA_COMPONENTS = 30

CLASS_NAMES = [
    "Africanized Honey Bees (Killer Bees)",
    "Aphids",
    "Armyworms",
    "Brown Marmorated Stink Bugs",
    "Cabbage Loopers",
    "Citrus Canker",
    "Colorado Potato Beetles",
    "Corn Borers",
    "Corn Earworms",
    "Fall Armyworms",
    "Fruit Flies",
    "Spider Mites",
    "Thrips",
    "Tomato Hornworms",
    "Western Corn Rootworms",
]

SHORT_NAMES = [
    "Killer Bees",
    "Aphids",
    "Armyworms",
    "Stink Bugs",
    "Cab. Loopers",
    "Citrus Canker",
    "Potato Beetles",
    "Corn Borers",
    "Corn Earworms",
    "Fall Armyworms",
    "Fruit Flies",
    "Spider Mites",
    "Thrips",
    "Hornworms",
    "Corn Rootworms",
]
