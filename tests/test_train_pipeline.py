import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from features import LABEL_COLUMN, select_features
from generate_data import generate


class TestTrainingPipeline(unittest.TestCase):

    def test_random_forest_beats_trivial_baseline(self):
        df = generate(n_rows=1500, seed=3)
        X = select_features(df)
        y = df[LABEL_COLUMN]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=3, stratify=y
        )

        model = RandomForestClassifier(n_estimators=100, random_state=3, n_jobs=-1)
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)

        # a model that always guessed "human" would score ~0.70 given the 70/30
        # class split baked into generate() - the real model should clear that
        self.assertGreater(accuracy, 0.85)

    def test_predict_proba_shape(self):
        df = generate(n_rows=300, seed=4)
        X = select_features(df)
        y = df[LABEL_COLUMN]

        model = RandomForestClassifier(n_estimators=50, random_state=4)
        model.fit(X, y)
        probs = model.predict_proba(X)

        self.assertEqual(probs.shape, (len(X), 2))


if __name__ == "__main__":
    unittest.main()
