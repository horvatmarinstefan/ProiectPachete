
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)
sns.set_theme(style="whitegrid")


file_path = "Bucharest_HousePriceDataset.csv"
df = pd.read_csv(file_path)

print("Primele 5 rânduri:")
print(df.head(), "\n")

print("Dimensiunea datasetului:", df.shape)
print("\nTipuri de date:")
print(df.dtypes)


print("\nInfo:")
print(df.info())

print("\nStatistici descriptive:")
print(df.describe().T)


missing = df.isnull().sum().sort_values(ascending=False)
missing_pct = (df.isnull().mean() * 100).sort_values(ascending=False)

missing_df = pd.DataFrame({
    "Valori lipsă": missing,
    "Procent (%)": missing_pct.round(2)
})

print("\nValori lipsă:")
print(missing_df)

plt.figure(figsize=(10, 4))
missing.plot(kind="bar")
plt.title("Numărul valorilor lipsă pe coloană")
plt.ylabel("Număr valori lipsă")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


categorical_cols = ["Nr Camere", "Sector", "Scor"]
continuous_cols = ["Suprafata", "Etaj", "Total Etaje", "Pret"]

print("\nColoane categorice:", categorical_cols)
print("Coloane continue:", continuous_cols)


#  Histograme pentru variabilele continue

for col in continuous_cols:
    plt.figure(figsize=(7, 4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f"Distribuția variabilei: {col}")
    plt.xlabel(col)
    plt.ylabel("Frecvență")
    plt.tight_layout()
    plt.show()

#Countplot pentru coloanele categorice
for col in categorical_cols:
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x=col, order=sorted(df[col].dropna().unique()))
    plt.title(f"Distribuția categoriilor pentru: {col}")
    plt.xlabel(col)
    plt.ylabel("Număr observații")
    plt.tight_layout()
    plt.show()

# Boxplot pentru toate variabilele numerice
for col in df.columns:
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot - {col}")
    plt.tight_layout()
    plt.show()

#  Relația dintre variabile și preț
# Scatterplot: Suprafata vs Pret
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="Suprafata", y="Pret", alpha=0.6)
plt.title("Relația dintre Suprafață și Preț")
plt.tight_layout()
plt.show()

# Scatterplot + trend
plt.figure(figsize=(7, 5))
sns.regplot(data=df, x="Suprafata", y="Pret", scatter_kws={"alpha": 0.4}, line_kws={"linewidth": 2})
plt.title("Suprafață vs Preț (cu linie de trend)")
plt.tight_layout()
plt.show()

# Boxplot: Pret vs Nr Camere
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Nr Camere", y="Pret")
plt.title("Prețul în funcție de numărul de camere")
plt.tight_layout()
plt.show()

# Boxplot: Pret vs Sector
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Sector", y="Pret")
plt.title("Prețul în funcție de sector")
plt.tight_layout()
plt.show()

# Boxplot: Pret vs Scor
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Scor", y="Pret")
plt.title("Prețul în funcție de scor")
plt.tight_layout()
plt.show()

# Corelații între variabile
corr = df.corr(numeric_only=True)

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", square=True)
plt.title("Matricea de corelație")
plt.tight_layout()
plt.show()

#Pairplot  - pentru relații multiple
pairplot_cols = ["Suprafata", "Pret", "Nr Camere", "Scor"]
sample_df = df[pairplot_cols].sample(min(1000, len(df)), random_state=42)

sns.pairplot(sample_df, diag_kind="kde")
plt.suptitle("Pairplot pentru variabile importante", y=1.02)
plt.show()

# Identificarea outlierilor cu metoda IQR
def find_outliers_iqr(dataframe, col):
    q1 = dataframe[col].quantile(0.25)
    q3 = dataframe[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = dataframe[(dataframe[col] < lower) | (dataframe[col] > upper)]
    return outliers, lower, upper

for col in ["Suprafata", "Pret", "Etaj", "Total Etaje"]:
    outliers, lower, upper = find_outliers_iqr(df, col)
    print(f"\n{col}")
    print(f"Limita inferioară: {lower:.2f}")
    print(f"Limita superioară: {upper:.2f}")
    print(f"Număr outlieri: {len(outliers)}")


df["Pret_pe_mp"] = df["Pret"] / df["Suprafata"]
df["Este_Ultimul_Etaj"] = (df["Etaj"] == df["Total Etaje"]).astype(int)
df["Este_Parter"] = (df["Etaj"] == 0).astype(int)

print("\nPrimele rânduri cu noile coloane:")
print(df[["Suprafata", "Pret", "Pret_pe_mp", "Etaj", "Total Etaje", "Este_Ultimul_Etaj", "Este_Parter"]].head())

# Distribuția prețului pe mp
plt.figure(figsize=(7, 4))
sns.histplot(df["Pret_pe_mp"], kde=True, bins=30)
plt.title("Distribuția prețului pe metru pătrat")
plt.tight_layout()
plt.show()

# Preț pe mp în funcție de sector
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Sector", y="Pret_pe_mp")
plt.title("Preț/mp în funcție de sector")
plt.tight_layout()
plt.show()

#  Transformare logaritmică pentru preț
df["Pret_log"] = np.log1p(df["Pret"])

plt.figure(figsize=(7, 4))
sns.histplot(df["Pret"], kde=True, bins=30)
plt.title("Distribuția prețului (original)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 4))
sns.histplot(df["Pret_log"], kde=True, bins=30)
plt.title("Distribuția logaritmică a prețului")
plt.tight_layout()
plt.show()


print("\nPreț mediu pe sector:")
print(df.groupby("Sector")["Pret"].mean().sort_values(ascending=False))

print("\nPreț mediu pe număr de camere:")
print(df.groupby("Nr Camere")["Pret"].mean().sort_values())

print("\nPreț mediu pe scor:")
print(df.groupby("Scor")["Pret"].mean().sort_values())

# Barplot: preț mediu pe sector
sector_price = df.groupby("Sector", as_index=False)["Pret"].mean()

plt.figure(figsize=(8, 5))
sns.barplot(data=sector_price, x="Sector", y="Pret")
plt.title("Prețul mediu pe sector")
plt.tight_layout()
plt.show()

