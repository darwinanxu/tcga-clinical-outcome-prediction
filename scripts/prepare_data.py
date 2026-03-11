import pandas as pd
from pathlib import Path


RAW_DIR = Path("data/raw/stad_tcga")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_expression():

    expr = pd.read_csv(
        RAW_DIR / "data_mrna_seq_v2_rsem.txt",
        sep="\t",
        comment="#"
    )

    print("Raw expression shape:", expr.shape)

    # gene name
    expr = expr.drop(columns=["Entrez_Gene_Id"])

    # gene symbols
    expr = expr.set_index("Hugo_Symbol")

    # transpose
    expr = expr.T

    expr.index.name = "sample_id"

    print("Expression after transpose:", expr.shape)

    return expr


def extract_patient_id(expr):

    # TCGA sample format
    # TCGA-XX-XXXX-01A → TCGA-XX-XXXX
    expr["PATIENT_ID"] = expr.index.str[:12]

    return expr


def load_clinical():

    clinical = pd.read_csv(
        RAW_DIR / "data_clinical_patient.txt",
        sep="\t",
        comment="#"
    )

    print("Clinical shape:", clinical.shape)

    return clinical


def build_survival_labels(clinical):

    clinical["time"] = clinical["OS_MONTHS"]

    clinical["event"] = clinical["OS_STATUS"].apply(
        lambda x: 1 if "DECEASED" in str(x) else 0
    )

    labels = clinical[["PATIENT_ID", "time", "event"]]

    labels = labels.dropna()

    print("Survival labels:", labels.shape)

    return labels


def merge_dataset(expr, labels):

    df = expr.merge(
        labels,
        on="PATIENT_ID",
        how="inner"
    )

    print("Merged dataset:", df.shape)

    return df


def save_dataset(df):

    out_path = PROCESSED_DIR / "tcga_stad_survival_dataset.csv"

    df.to_csv(out_path, index=False)

    print("Saved dataset to:", out_path)


def main():

    print("\nLoading expression")
    expr = load_expression()

    print("\nExtracting patient IDs")
    expr = extract_patient_id(expr)

    print("\nLoading clinical")
    clinical = load_clinical()

    print("\nBuilding survival labels")
    labels = build_survival_labels(clinical)

    print("\nMerging dataset")
    df = merge_dataset(expr, labels)

    print("\nSaving dataset")
    save_dataset(df)


if __name__ == "__main__":
    main()