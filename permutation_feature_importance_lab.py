"""Permutation feature importance, from scratch.

A model is trained once.  Then each feature column is shuffled
in the test set: if accuracy collapses, the model truly relied
on that feature; if nothing changes, the feature is decoration.
This works for any model and exposes useless noise columns.
"""

import math
import random


class NearestCentroid:
    """Simple classifier: predict the class with the closest centroid."""

    def fit(self, features, labels):
        self.classes = sorted(set(labels))
        self.centroids = {}
        for label in self.classes:
            rows = [row for row, y in zip(features, labels) if y == label]
            self.centroids[label] = [
                sum(row[d] for row in rows) / len(rows)
                for d in range(len(features[0]))
            ]
        return self

    def predict_one(self, row):
        return min(self.classes,
                   key=lambda c: math.dist(row, self.centroids[c]))

    def accuracy(self, features, labels):
        correct = sum(1 for row, y in zip(features, labels)
                      if self.predict_one(row) == y)
        return correct / len(labels)


def permutation_importance(model, features, labels, feature_names,
                           repeats=8, seed=13):
    """Accuracy drop when each column is shuffled, averaged over repeats."""
    rng = random.Random(seed)
    baseline = model.accuracy(features, labels)
    results = {}
    for column, name in enumerate(feature_names):
        drops = []
        for _ in range(repeats):
            shuffled = [list(row) for row in features]
            values = [row[column] for row in shuffled]
            rng.shuffle(values)
            for row, value in zip(shuffled, values):
                row[column] = value
            drops.append(baseline - model.accuracy(shuffled, labels))
        mean_drop = sum(drops) / len(drops)
        spread = math.sqrt(sum((d - mean_drop) ** 2 for d in drops) / len(drops))
        results[name] = (mean_drop, spread)
    return baseline, results


def make_dataset(seed=8):
    """Pass/fail data where study hours matter and shoe size does not."""
    rng = random.Random(seed)
    features, labels = [], []
    for _ in range(240):
        study_hours = rng.uniform(0, 10)
        sleep_hours = rng.uniform(4, 9)
        shoe_size = rng.uniform(5, 11)          # pure noise
        lucky_number = rng.randint(1, 99)       # pure noise
        score = study_hours * 9 + sleep_hours * 3 + rng.gauss(0, 8)
        features.append([study_hours, sleep_hours, shoe_size, lucky_number])
        labels.append(1 if score > 75 else 0)
    return features, labels


def standardise(train, test):
    """Z-score features using training statistics (fair distances)."""
    columns = len(train[0])
    means = [sum(row[d] for row in train) / len(train) for d in range(columns)]
    sds = []
    for d in range(columns):
        variance = sum((row[d] - means[d]) ** 2 for row in train) / len(train)
        sds.append(math.sqrt(variance) or 1.0)
    scale = lambda rows: [[(row[d] - means[d]) / sds[d]
                           for d in range(columns)] for row in rows]
    return scale(train), scale(test)


def main():
    names = ["study_hours", "sleep_hours", "shoe_size", "lucky_number"]
    features, labels = make_dataset()
    split = 160
    train_x, test_x = standardise(features[:split], features[split:])
    train_y, test_y = labels[:split], labels[split:]
    model = NearestCentroid().fit(train_x, train_y)
    baseline, importance = permutation_importance(
        model, test_x, test_y, names)
    print("Permutation Feature Importance Lab")
    print("=" * 40)
    print(f"Baseline test accuracy: {baseline:.3f}\n")
    ranked = sorted(importance.items(), key=lambda item: item[1][0],
                    reverse=True)
    for name, (drop, spread) in ranked:
        bar = "#" * max(0, int(drop * 60))
        print(f"{name:14s} importance {drop:+.3f} +/- {spread:.3f} {bar}")
    print("\nNoise features (shoe size, lucky number) should sit near zero.")


if __name__ == "__main__":
    main()
