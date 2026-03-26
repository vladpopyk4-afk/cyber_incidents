import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from datetime import datetime

# Налаштування сторінки
st.set_page_config(page_title="Аналіз кіберінцидентів", layout="wide")
st.title("🛡️ Аналіз кіберінцидентів")

# -------------------------------------------------------------------
# Бічна панель: завантаження даних
# -------------------------------------------------------------------
st.sidebar.header("Завантаження даних")
uploaded_file = st.sidebar.file_uploader("Завантажте CSV-файл", type=["csv"])

# -------------------------------------------------------------------
# Функція завантаження та обробки даних
# -------------------------------------------------------------------
def load_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        # Приводимо назви колонок до стандарту (англ. варіант)
        possible_names = {
            'date': ['date', 'дата', 'Дата', 'DATE', 'дата_інциденту'],
            'attack_type': ['attack_type', 'тип атаки', 'Тип атаки', 'type', 'attack', 'тип_атаки'],
            'sector': ['sector', 'сектор', 'Сектор', 'industry', 'галузь'],
            'losses': ['losses', 'убытки', 'Убытки', 'loss', 'cost', 'збитки', 'втрати']
        }
        rename_map = {}
        for standard, variants in possible_names.items():
            for col in df.columns:
                if col.lower() in [v.lower() for v in variants]:
                    rename_map[col] = standard
                    break
        df.rename(columns=rename_map, inplace=True)

        # Перевіряємо наявність необхідних колонок
        required = ['date', 'attack_type', 'sector', 'losses']
        missing = [col for col in required if col not in df.columns]
        if missing:
            st.error(f"У файлі відсутні колонки: {missing}. Переконайтеся, що вони є, або перейменуйте.")
            return None
    else:
        # Генеруємо демо-дані
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', '2024-12-31', freq='D')
        n = 2000
        data = []
        attack_types = ['Фішинг', 'Шкідливе ПЗ', 'Ransomware', 'DDoS', 'Витік даних', 'Внутрішня загроза']
        sectors = ['Фінанси', 'Охорона здоров\'я', 'Уряд', 'Енергетика', 'Роздрібна торгівля', 'Виробництво', 'Телеком']
        for _ in range(n):
            date = np.random.choice(dates)
            attack_type = np.random.choice(attack_types)
            sector = np.random.choice(sectors)
            losses = np.random.uniform(1000, 500000)
            data.append([date, attack_type, sector, losses])
        df = pd.DataFrame(data, columns=['date', 'attack_type', 'sector', 'losses'])

    # Перетворюємо дату
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    return df

# Завантажуємо дані
df = load_data(uploaded_file)
if df is None:
    st.stop()

# -------------------------------------------------------------------
# Фільтри
# -------------------------------------------------------------------
st.sidebar.header("Фільтри")

# Рік
years = sorted(df['year'].unique())
selected_years = st.sidebar.multiselect("Рік", years, default=years)

# Тип атаки
attack_types = sorted(df['attack_type'].unique())
selected_attack_types = st.sidebar.multiselect("Тип атаки", attack_types, default=attack_types)

# Сектор
sectors = sorted(df['sector'].unique())
selected_sectors = st.sidebar.multiselect("Сектор", sectors, default=sectors)

# Застосовуємо фільтри
filtered_df = df[
    (df['year'].isin(selected_years)) &
    (df['attack_type'].isin(selected_attack_types)) &
    (df['sector'].isin(selected_sectors))
]

if filtered_df.empty:
    st.warning("Немає даних для вибраних фільтрів.")
    st.stop()

# -------------------------------------------------------------------
# Статистика за секторами
# -------------------------------------------------------------------
st.subheader("📊 Статистика за секторами")

# Групуємо за сектором: кількість атак та сума збитків
sector_stats = filtered_df.groupby('sector').agg(
    total_attacks=('attack_type', 'count'),
    total_losses=('losses', 'sum')
).reset_index()

# Візуалізація
col1, col2 = st.columns(2)
with col1:
    fig_attacks = px.bar(sector_stats, x='sector', y='total_attacks',
                         title='Кількість атак за секторами',
                         color='sector', text='total_attacks')
    st.plotly_chart(fig_attacks, use_container_width=True)
with col2:
    fig_losses = px.bar(sector_stats, x='sector', y='total_losses',
                        title='Сума збитків за секторами (тис.)',
                        color='sector', text='total_losses')
    fig_losses.update_traces(texttemplate='%{y:.0f}', textposition='outside')
    st.plotly_chart(fig_losses, use_container_width=True)

# -------------------------------------------------------------------
# Динаміка за роками
# -------------------------------------------------------------------
st.subheader("📈 Динаміка за роками")
yearly = filtered_df.groupby('year').agg(
    total_attacks=('attack_type', 'count'),
    total_losses=('losses', 'sum')
).reset_index()

fig_yearly = go.Figure()
fig_yearly.add_trace(go.Bar(x=yearly['year'], y=yearly['total_attacks'],
                             name='Кількість атак', yaxis='y1'))
fig_yearly.add_trace(go.Scatter(x=yearly['year'], y=yearly['total_losses'],
                                 name='Збитки (тис.)', yaxis='y2', mode='lines+markers'))
fig_yearly.update_layout(
    yaxis=dict(title="Кількість атак"),
    yaxis2=dict(title="Збитки (тис.)", overlaying='y', side='right')
)
st.plotly_chart(fig_yearly, use_container_width=True)

# -------------------------------------------------------------------
# Розподіл за типом атаки
# -------------------------------------------------------------------
st.subheader("📊 Розподіл за типом атаки")
attack_stats = filtered_df.groupby('attack_type').size().reset_index(name='count')
fig_attack = px.pie(attack_stats, values='count', names='attack_type',
                    title='Частка типів атак')
st.plotly_chart(fig_attack, use_container_width=True)

# -------------------------------------------------------------------
# Кластеризація інцидентів (K-Means)
# -------------------------------------------------------------------
st.subheader("🧠 Кластеризація інцидентів (K-Means)")

# Обираємо ознаки для кластеризації
features_for_clustering = ['losses', 'month', 'day_of_week']

# Створюємо матрицю ознак
X = filtered_df[features_for_clustering].copy()
# Масштабуємо
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Параметри кластеризації
n_clusters = st.slider("Кількість кластерів", min_value=2, max_value=10, value=3, step=1)
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)
filtered_df['cluster'] = clusters

# Візуалізація кластерів за допомогою PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
pca_df['cluster'] = clusters
pca_df['sector'] = filtered_df['sector'].values
pca_df['attack_type'] = filtered_df['attack_type'].values

fig_clusters = px.scatter(pca_df, x='PC1', y='PC2', color='cluster',
                          hover_data=['sector', 'attack_type'],
                          title=f'Візуалізація кластерів (PCA, K={n_clusters})')
st.plotly_chart(fig_clusters, use_container_width=True)

# Аналіз кластерів: середні значення ознак
cluster_summary = filtered_df.groupby('cluster')[features_for_clustering].mean()
st.write("**Середні значення ознак по кластерах:**")
st.dataframe(cluster_summary)

# Розподіл секторів по кластерах
cluster_sector = pd.crosstab(filtered_df['cluster'], filtered_df['sector'])
st.write("**Розподіл секторів по кластерах:**")
st.dataframe(cluster_sector)

# -------------------------------------------------------------------
# Таблиця даних
# -------------------------------------------------------------------
st.subheader("📄 Дані після фільтрації")
st.dataframe(filtered_df, use_container_width=True)

# Кнопка завантаження
csv = filtered_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Завантажити відфільтровані дані (CSV)",
    data=csv,
    file_name="cyber_incidents_filtered.csv",
    mime="text/csv"
)