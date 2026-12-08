
import csv

# Path to the LoTTE technology development dataset
DATASET_PATH = "data/lotte/technology/dev/collection.tsv"


def load_passages():
    print("Loading LoTTE passages...")

    passages = []

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        reader = csv.reader(file, delimiter="\t")

        for row in reader:

            if len(row) >= 2:

                passage = {
                    "passage_id": int(row[0]),
                    "text": row[1]
                }

                passages.append(passage)

    print("\nDataset loaded successfully!")
    print("Total passages:", len(passages))

    print("\nFirst 5 passages:")

    for passage in passages[:5]:
        print(passage)

    return passages


if __name__ == "__main__":
    passages = load_passages()
