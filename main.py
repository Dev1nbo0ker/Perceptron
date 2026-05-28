from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


RANDOM_STATE = 42
DATA_DIR = Path("house-prices-advanced-regression-techniques")
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
OUTPUT_DIR = Path("outputs")
CLASS_NAMES = np.array(["Low", "Medium", "High"])


def set_seed(seed: int = RANDOM_STATE) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_price_classes(prices: pd.Series) -> tuple[np.ndarray, tuple[float, float]]:
    low_threshold, high_threshold = prices.quantile([1 / 3, 2 / 3]).to_numpy()
    labels = np.digitize(prices.to_numpy(), bins=[low_threshold, high_threshold], right=True)
    return labels.astype(np.int64), (float(low_threshold), float(high_threshold))


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


class HousePriceMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    input_dim: int,
    epochs: int = 200,
    batch_size: int = 64,
    learning_rate: float = 0.001,
) -> tuple[HousePriceMLP, list[float]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HousePriceMLP(input_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    losses: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)

        epoch_loss = total_loss / len(dataset)
        losses.append(epoch_loss)
        if epoch == 1 or epoch % 20 == 0:
            print(f"Epoch {epoch:03d}/{epochs} - loss: {epoch_loss:.4f}")

    return model, losses


def predict(model: HousePriceMLP, features: np.ndarray) -> np.ndarray:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(features, dtype=torch.float32).to(device)
        logits = model(x_tensor)
        return torch.argmax(logits, dim=1).cpu().numpy()


def plot_price_distribution(prices: pd.Series, thresholds: tuple[float, float]) -> None:
    plt.figure(figsize=(9, 5))
    plt.hist(prices, bins=40, color="#4C78A8", edgecolor="white")
    plt.axvline(thresholds[0], color="#F58518", linestyle="--", label=f"33%: {thresholds[0]:.0f}")
    plt.axvline(thresholds[1], color="#E45756", linestyle="--", label=f"66%: {thresholds[1]:.0f}")
    plt.title("SalePrice Distribution")
    plt.xlabel("SalePrice")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "price_distribution.png", dpi=160)
    plt.close()


def plot_class_distribution(labels: np.ndarray) -> None:
    counts = np.bincount(labels, minlength=3)
    plt.figure(figsize=(7, 5))
    plt.bar(CLASS_NAMES, counts, color=["#4C78A8", "#54A24B", "#E45756"])
    plt.title("House Price Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=160)
    plt.close()


def plot_loss_curve(losses: list[float]) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(losses) + 1), losses, color="#4C78A8")
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Cross Entropy Loss")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve.png", dpi=160)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Validation Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(np.arange(3), CLASS_NAMES)
    plt.yticks(np.arange(3), CLASS_NAMES)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            plt.text(col, row, cm[row, col], ha="center", va="center", color="black")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()


def main() -> None:
    set_seed()
    OUTPUT_DIR.mkdir(exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")

    y, thresholds = make_price_classes(train_df["SalePrice"])
    print(f"Class thresholds: Low <= {thresholds[0]:.0f}, Medium <= {thresholds[1]:.0f}, High > {thresholds[1]:.0f}")
    for class_name, count in zip(CLASS_NAMES, np.bincount(y, minlength=3)):
        print(f"{class_name}: {count}")

    plot_price_distribution(train_df["SalePrice"], thresholds)
    plot_class_distribution(y)

    x = train_df.drop(columns=["Id", "SalePrice"])
    x_test = test_df.drop(columns=["Id"])

    x_train_raw, x_val_raw, y_train, y_val = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    preprocessor = build_preprocessor(x_train_raw)
    x_train = preprocessor.fit_transform(x_train_raw).astype(np.float32)
    x_val = preprocessor.transform(x_val_raw).astype(np.float32)
    x_test_processed = preprocessor.transform(x_test).astype(np.float32)
    print(f"Processed feature count: {x_train.shape[1]}")

    model, losses = train_model(x_train, y_train, input_dim=x_train.shape[1])
    plot_loss_curve(losses)

    val_pred = predict(model, x_val)
    accuracy = accuracy_score(y_val, val_pred)
    cm = confusion_matrix(y_val, val_pred, labels=[0, 1, 2])
    plot_confusion_matrix(cm)

    print(f"\nValidation accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(y_val, val_pred, target_names=CLASS_NAMES))
    print("Confusion matrix:")
    print(cm)

    print("\nPrediction examples:")
    example_count = min(10, len(y_val))
    for idx in range(example_count):
        true_label = CLASS_NAMES[y_val[idx]]
        pred_label = CLASS_NAMES[val_pred[idx]]
        print(f"Sample {idx + 1}: true={true_label}, predicted={pred_label}")

    test_pred = predict(model, x_test_processed)
    submission = pd.DataFrame(
        {
            "Id": test_df["Id"],
            "PredictedClass": CLASS_NAMES[test_pred],
        }
    )
    submission.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    print(f"\nSaved outputs to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
