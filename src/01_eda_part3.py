import pandas as pd

df = pd.read_csv('data/raw/data.csv')

print('=' * 60)
print('7. NUMBER OF ROOMS')
print('=' * 60)
print(df['Number of rooms'].value_counts().sort_index())
print()

print('=' * 60)
print('8. APARTMENT TYPE')
print('=' * 60)
print(df['Apartment type'].value_counts())
print()

print('=' * 60)
print('9. METRO STATION — кардинальность')
print('=' * 60)
print('Unique stations:', df['Metro station'].nunique())
print('Top 30 stations:')
print(df['Metro station'].value_counts().head(30))
print()

print('=' * 60)
print('10. REGION')
print('=' * 60)
print(df['Region'].value_counts())
print()

print('=' * 60)
print('11. RENOVATION')
print('=' * 60)
print(df['Renovation'].value_counts())
print()

print('=' * 60)
print('12. АНАЛИЗ ВЫБРОСОВ')
print('=' * 60)
# Floor outliers
print('Floor > 50:', (df['Floor'] > 50).sum())
print('Number of floors > 50:', (df['Number of floors'] > 50).sum())
# Area outliers
print('Area > 500:', (df['Area'] > 500).sum())
# Price outliers
q75 = df['Price'].quantile(0.75)
iqr = df['Price'].quantile(0.99) - df['Price'].quantile(0.01)
print('Price > Q99:', (df['Price'] > df['Price'].quantile(0.99)).sum())
print('Price < Q1:', (df['Price'] < df['Price'].quantile(0.01)).sum())
