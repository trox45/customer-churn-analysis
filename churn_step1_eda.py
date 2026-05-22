import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load data ─────────────────────────────────────────────────
df = pd.read_excel('telco_churn.xlsx')

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nChurn distribution:")
print(df['Churn'].value_counts())

# ── 2. Churn rate ────────────────────────────────────────────────
churn_rate = df['Churn'].value_counts(normalize=True) * 100
print(f"\nChurn Rate: {churn_rate['Yes']:.1f}%")
print(f"Retention Rate: {churn_rate['No']:.1f}%")

# ── 3. Churn by Contract type ────────────────────────────────────
contract_churn = df.groupby('Contract')['Churn'].value_counts(normalize=True).unstack() * 100

plt.figure(figsize=(10, 5))
contract_churn['Yes'].plot(kind='bar', color=['red','orange','green'])
plt.title('Churn Rate by Contract Type')
plt.xlabel('Contract Type')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('churn_by_contract.png')
print("\nChurn by contract chart saved!")

# ── 4. Churn by Internet Service ─────────────────────────────────
internet_churn = df.groupby('InternetService')['Churn'].value_counts(normalize=True).unstack() * 100

plt.figure(figsize=(8, 5))
internet_churn['Yes'].plot(kind='bar', color=['blue','orange','green'])
plt.title('Churn Rate by Internet Service')
plt.xlabel('Internet Service')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('churn_by_internet.png')
print("Churn by internet chart saved!")

# ── 5. Monthly Charges vs Churn ──────────────────────────────────
plt.figure(figsize=(8, 5))
df.boxplot(column='MonthlyCharges', by='Churn', color=dict(boxes='blue', whiskers='blue', medians='red', caps='blue'))
plt.title('Monthly Charges by Churn Status')
plt.suptitle('')
plt.xlabel('Churn')
plt.ylabel('Monthly Charges ($)')
plt.tight_layout()
plt.savefig('charges_vs_churn.png')
print("Charges vs churn chart saved!")

# ── 6. Tenure vs Churn ───────────────────────────────────────────
plt.figure(figsize=(8, 5))
df[df['Churn']=='Yes']['tenure'].hist(alpha=0.7, color='red', label='Churned', bins=15)
df[df['Churn']=='No']['tenure'].hist(alpha=0.7, color='green', label='Retained', bins=15)
plt.title('Tenure Distribution by Churn Status')
plt.xlabel('Tenure (months)')
plt.ylabel('Count')
plt.legend()
plt.tight_layout()
plt.savefig('tenure_vs_churn.png')
print("Tenure vs churn chart saved!")

# ── 7. Save cleaned data ─────────────────────────────────────────
df.to_csv('churn_cleaned.csv', index=False)
print("\nCleaned data saved to churn_cleaned.csv")
print("\nKey Stats:")
print(f"  Total customers: {len(df)}")
print(f"  Churned: {(df['Churn']=='Yes').sum()}")
print(f"  Retained: {(df['Churn']=='No').sum()}")
print(f"  Avg Monthly Charges (Churned): ${df[df['Churn']=='Yes']['MonthlyCharges'].mean():.2f}")
print(f"  Avg Monthly Charges (Retained): ${df[df['Churn']=='No']['MonthlyCharges'].mean():.2f}")
print(f"  Avg Tenure (Churned): {df[df['Churn']=='Yes']['tenure'].mean():.1f} months")
print(f"  Avg Tenure (Retained): {df[df['Churn']=='No']['tenure'].mean():.1f} months")
