import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
import mplfinance as mpf
import seaborn as sns
import CODEWARS_testinG

# Настройки программы
SYMBOL = 'EURUSD=X'  # Валютная пара
TIMEFRAMES = {
    '1h': 'Час',
    '1d': 'День',
    '1wk': 'Неделя',
    '1mo': 'Месяц'
}
PATTERN_LENGTH = 20  # Длина искомого паттерна
HISTORY_YEARS = 2  # Глубина истории
ANALYSIS_POINTS = 5  # Количество точек для анализа


def download_data(symbol, timeframe):
    """Загрузка исторических данных с обработкой ошибок"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=HISTORY_YEARS * 365)

    try:
        data = yf.download(
            tickers=symbol,
            interval=timeframe,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True
        )
        return data[['Open', 'High', 'Low', 'Close', 'Volume']]
    except Exception as e:
        print(f"Ошибка при загрузке данных ({timeframe}): {e}")
        return pd.DataFrame()


def preprocess_data(data, pattern_length):
    """Расширенная подготовка данных с техническими индикаторами"""
    # Добавление технических индикаторов
    data['SMA20'] = CODEWARS_testinG.SMA(data['Close'], timeperiod=20)
    data['RSI'] = CODEWARS_testinG.RSI(data['Close'], timeperiod=14)
    data['MACD'], data['MACD_signal'], _ = CODEWARS_testinG.MACD(data['Close'])

    # Нормализация данных
    scaler = StandardScaler()
    features = data[['Close', 'SMA20', 'RSI', 'MACD']].dropna()
    scaled_data = scaler.fit_transform(features).mean(axis=1)

    # Извлечение последовательных паттернов
    patterns = []
    valid_indices = []
    for i in range(len(scaled_data) - pattern_length + 1):
        pattern = scaled_data[i:i + pattern_length]
        patterns.append(pattern)
        valid_indices.append(i)

    return np.array(patterns), valid_indices


def find_similar_patterns(current_pattern, historical_patterns):
    """Расширенный поиск похожих паттернов с несколькими метриками"""
    # Вычисление схожести по разным метрикам
    cosine_sim = 1 - cdist([current_pattern], historical_patterns, 'cosine')[0]
    euclidean_sim = 1 / (1 + cdist([current_pattern], historical_patterns, 'euclidean')[0])

    # Комбинированная метрика схожести
    combined_sim = (cosine_sim * 0.6 + euclidean_sim * 0.4)
    return combined_sim


def analyze_pattern_outcomes(data, pattern_indices, pattern_length):
    """Анализ последствий после выявленных паттернов"""
    outcomes = []
    for idx in pattern_indices:
        start_idx = idx + pattern_length
        end_idx = start_idx + pattern_length

        if end_idx < len(data):
            future_prices = data['Close'].iloc[start_idx:end_idx]
            max_price = future_prices.max()
            min_price = future_prices.min()
            current_close = data['Close'].iloc[idx + pattern_length - 1]

            outcome = {
                'max_change': (max_price - current_close) / current_close * 100,
                'min_change': (min_price - current_close) / current_close * 100,
                'final_change': (future_prices.iloc[-1] - current_close) / current_close * 100
            }
            outcomes.append(outcome)

    return pd.DataFrame(outcomes)


def plot_candlestick(data, pattern_idx, timeframe):
    """Создание свечного графика с выделением паттерна"""
    start_idx = max(0, pattern_idx - PATTERN_LENGTH)
    end_idx = min(len(data), pattern_idx + PATTERN_LENGTH * 2)

    subset = data.iloc[start_idx:end_idx].copy()
    pattern_start = pattern_idx - start_idx
    pattern_end = pattern_start + PATTERN_LENGTH

    # Создание стиля для выделения паттерна
    ap = [
        mpf.make_addplot(subset['SMA20'], color='blue', width=0.7),
        mpf.make_addplot(subset['RSI'], panel=1, color='purple', ylabel='RSI'),
        mpf.make_addplot(subset['MACD'], panel=2, color='teal', ylabel='MACD'),
    ]

    # Выделение области паттерна
    pattern_box = [
        (pattern_start, pattern_end),
        (subset['Low'].min() * 0.998, subset['High'].max() * 1.002)
    ]

    fig, axes = mpf.plot(
        subset,
        type='candle',
        style='charles',
        title=f'{SYMBOL} | {TIMEFRAMES[timeframe]} | Pattern at {data.index[pattern_idx].strftime("%Y-%m-%d")}',
        addplot=ap,
        figratio=(14, 8),
        volume=True,
        panel_ratios=(3, 1, 1, 1),
        returnfig=True,
        show_nontrading=False,
        alines=dict(alines=[pattern_box], colors=['orange'], linewidths=[3], alpha=[0.3])
    )

    # Добавление индикаторов
    axes[0].legend(['SMA20'])
    axes[2].axhline(70, color='red', linestyle='--', alpha=0.3)
    axes[2].axhline(30, color='green', linestyle='--', alpha=0.3)

    plt.savefig(f'pattern_{timeframe}_{data.index[pattern_idx].strftime("%Y%m%d")}.png')
    plt.close()


def plot_pattern_comparison(current_pattern, similar_patterns, similarities, timeframe):
    """Визуализация сравнения паттернов"""
    plt.figure(figsize=(14, 8))

    # Сортировка по схожести
    sorted_indices = np.argsort(similarities)[::-1][:ANALYSIS_POINTS]

    # Построение текущего паттерна
    plt.plot(current_pattern, 'r-', linewidth=3, label='Текущий паттерн')

    # Построение похожих паттернов
    for idx in sorted_indices:
        plt.plot(similar_patterns[idx], 'g-', alpha=0.5,
                 label=f'Similarity: {similarities[idx]:.2f}' if idx == sorted_indices[0] else "")

    plt.title(f'Сравнение паттернов ({TIMEFRAMES[timeframe]})')
    plt.xlabel('Временной интервал')
    plt.ylabel('Нормализованное значение')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'pattern_comparison_{timeframe}.png')
    plt.close()


def plot_outcomes_analysis(outcomes, timeframe):
    """Визуализация анализа результатов"""
    plt.figure(figsize=(14, 10))

    # Гистограмма максимальных изменений
    plt.subplot(2, 2, 1)
    sns.histplot(outcomes['max_change'], kde=True, bins=20)
    plt.title('Распределение максимального роста')
    plt.xlabel('Процент изменения')

    # Гистограмма минимальных изменений
    plt.subplot(2, 2, 2)
    sns.histplot(outcomes['min_change'], kde=True, bins=20, color='orange')
    plt.title('Распределение максимального падения')
    plt.xlabel('Процент изменения')

    # Точечный график взаимосвязи
    plt.subplot(2, 2, 3)
    plt.scatter(outcomes['max_change'], outcomes['min_change'], alpha=0.5)
    plt.xlabel('Максимальный рост (%)')
    plt.ylabel('Максимальное падение (%)')
    plt.title('Корреляция роста/падения')
    plt.axhline(0, color='gray', linestyle='--')
    plt.axvline(0, color='gray', linestyle='--')

    # Боксплот финальных изменений
    plt.subplot(2, 2, 4)
    sns.boxplot(x=outcomes['final_change'])
    plt.title('Финальное изменение цены')
    plt.xlabel('Процент изменения')

    plt.suptitle(f'Анализ последствий паттерна ({TIMEFRAMES[timeframe]})')
    plt.tight_layout()
    plt.savefig(f'outcomes_analysis_{timeframe}.png')
    plt.close()


def main():
    results = {}

    for timeframe, tf_name in TIMEFRAMES.items():
        print(f"\nАнализ таймфрейма: {tf_name}")

        # 1. Загрузка данных
        data = download_data(SYMBOL, timeframe)
        if data.empty:
            continue

        # 2. Подготовка данных
        patterns, valid_indices = preprocess_data(data, PATTERN_LENGTH)
        if len(patterns) == 0:
            print("Недостаточно данных для формирования паттернов")
            continue

        current_pattern = patterns[-1]

        # 3. Поиск похожих паттернов
        similarities = find_similar_patterns(current_pattern, patterns)

        # 4. Выбор наиболее похожих паттернов
        top_indices = np.argsort(similarities)[::-1][1:ANALYSIS_POINTS + 1]  # Пропускаем последний (текущий)
        top_patterns = patterns[top_indices]
        top_similarities = similarities[top_indices]

        print(f"Наиболее похожие паттерны (схожесть):")
        for i, sim in zip(top_indices, top_similarities):
            print(f"- {data.index[valid_indices[i]].strftime('%Y-%m-%d')}: {sim:.4f}")

        # 5. Анализ результатов
        outcomes = analyze_pattern_outcomes(data, [valid_indices[i] for i in top_indices], PATTERN_LENGTH)
        if not outcomes.empty:
            print("\nСредние результаты после выявленных паттернов:")
            print(f"Максимальный рост: {outcomes['max_change'].mean():.2f}%")
            print(f"Максимальное падение: {outcomes['min_change'].mean():.2f}%")
            print(f"Финальное изменение: {outcomes['final_change'].mean():.2f}%")

        # 6. Сохранение графиков
        plot_candlestick(data, valid_indices[-1], timeframe)
        plot_pattern_comparison(current_pattern, patterns, similarities, timeframe)
        if not outcomes.empty:
            plot_outcomes_analysis(outcomes, timeframe)

        # Сохранение результатов
        results[timeframe] = {
            'similarity_scores': top_similarities,
            'outcomes': outcomes.mean().to_dict() if not outcomes.empty else None
        }

    # 7. Сводный отчет
    print("\nСводный отчет по всем таймфреймам:")
    for timeframe, res in results.items():
        print(f"\n{TIMEFRAMES[timeframe]}:")
        print(f"Средняя схожесть: {np.mean(res['similarity_scores']):.4f}")
        if res['outcomes']:
            for k, v in res['outcomes'].items():
                print(f"{k}: {v:.2f}%")


if __name__ == "__main__":
    main()