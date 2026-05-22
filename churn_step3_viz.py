import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load data ─────────────────────────────────────────────────
df = pd.read_csv('churn_cleaned.csv')

# ── 2. Churn by Payment Method ───────────────────────────────────
payment_churn = df.groupby('PaymentMethod')['Churn'].value_counts(normalize=True).unstack() * 100

plt.figure(figsize=(12, 5))
payment_churn['Yes'].sort_values(ascending=False).plot(kind='bar', color='crimson')
plt.title('Churn Rate by Payment Method')
plt.xlabel('Payment Method')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig('churn_by_payment.png')
print("Payment method chart saved!")

# ── 3. Churn by Senior Citizen ───────────────────────────────────
senior_churn = df.groupby('SeniorCitizen')['Churn'].value_counts(normalize=True).unstack() * 100

plt.figure(figsize=(7, 5))
senior_churn['Yes'].plot(kind='bar', color=['steelblue', 'tomato'])
plt.title('Churn Rate by Senior Citizen Status')
plt.xlabel('Senior Citizen (0=No, 1=Yes)')
plt.ylabel('Churn Rate (%)')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('churn_by_senior.png')
print("Senior citizen chart saved!")

# ── 4. Revenue at risk ───────────────────────────────────────────
churned = df[df['Churn'] == 'Yes']
retained = df[df['Churn'] == 'No']

monthly_risk = churned['MonthlyCharges'].sum()
annual_risk  = monthly_risk * 12

print(f"\nRevenue at Risk:")
print(f"  Monthly: ${monthly_risk:,.2f}")
print(f"  Annual:  ${annual_risk:,.2f}")

# ── 5. Churn heatmap by Contract & Internet ──────────────────────
pivot = df.pivot_table(values='Churn', index='Contract',
                       columns='InternetService',
                       aggfunc=lambda x: (x=='Yes').mean() * 100)

plt.figure(figsize=(10, 5))
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='Reds',
            linewidths=0.5, cbar_kws={'label': 'Churn Rate (%)'})
plt.title('Churn Rate (%) by Contract Type and Internet Service')
plt.tight_layout()
plt.savefig('churn_heatmap.png')
print("Churn heatmap saved!")

# ── 6. Overall churn pie chart ───────────────────────────────────
churn_counts = df['Churn'].value_counts()
plt.figure(figsize=(6, 6))
plt.pie(churn_counts, labels=['Retained', 'Churned'],
        colors=['#2ecc71', '#e74c3c'],
        autopct='%1.1f%%', startangle=90,
        textprops={'fontsize': 13})
plt.title('Overall Churn Distribution', fontsize=14)
plt.tight_layout()
plt.savefig('churn_distribution.png')
print("Churn distribution chart saved!")

print("\nAll visualizations complete!")
print("\nKey Insights:")
print(f"  Top churn predictor: Payment Method & Contract Type")
print(f"  Monthly revenue at risk: ${monthly_risk:,.2f}")
print(f"  Annual revenue at risk: ${annual_risk:,.2f}")
print(f"  Avg tenure of churned customers: {churned['tenure'].mean():.1f} months")
print(f"  Avg monthly charges of churned: ${churned['MonthlyCharges'].mean():.2f}")
