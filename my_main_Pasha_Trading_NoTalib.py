import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
import seaborn as sns
from datetime import datetime, timedelta
import math

# Настройки программы
SYMBOL = 'EURUSD'  # Валютная пара
TIMEFRAMES = {
    '1h': 'Час',
    '1d': 'День',
    '1wk': 'Неделя',
    '1mo': 'Месяц'
}
PATTERN_LENGTH = 20  # Длина искомого паттерна
HISTORY_YEARS = 3  # Глубина истории
ANALYSIS_POINTS = 5  # Количество точек для анализа
SIMILARITY_THRESHOLD = 0.85  # Порог схожести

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
        # Проверяем наличие необходимых колонок
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_columns:
            if col not in data.columns:
                print(f"Отсутствует колонка {col} в данных")
                return pd.DataFrame()
                
        return data[required_columns]
    except Exception as e:
        print(f"Ошибка при загрузке данных ({timeframe}): {e}")
        return pd.DataFrame()

def calculate_sma(prices, window):
    """Простое скользящее среднее"""
    return prices.rolling(window=window).mean()

def calculate_rsi(prices, window=14):
    """Индекс относительной силы (RSI) с обработкой нулевых значений"""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    # Обработка случаев, когда avg_loss = 0
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    # Заменяем бесконечности и NaN
    rsi.replace([np.inf, -np.inf], 100, inplace=True)
    rsi.fillna(50, inplace=True)  # нейтральное значение при отсутствии движения
    
    return rsi

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """MACD без использования TA-Lib"""
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line

def preprocess_data(data, pattern_length):
    """Подготовка данных с самописными индикаторами"""
    if data.empty:
        return np.array([]), [], data

    # Рассчитываем технические индикаторы
    data = data.copy()
    data['SMA20'] = calculate_sma(data['Close'], 20)
    data['RSI'] = calculate_rsi(data['Close'])
    macd, signal = calculate_macd(data['Close'])
    data['MACD'] = macd
    data['MACD_signal'] = signal

    # Заполняем пропущенные значения
    data.fillna(method='bfill', inplace=True)
    data.dropna(inplace=True)

    # Нормализация данных (только для паттернов)
    patterns = []
    valid_indices = []
    
    for i in range(len(data) - pattern_length + 1):
        # Нормализация только текущего окна данных (избегаем look-ahead bias)
        window = data['Close'].iloc[i:i + pattern_length]
        close_mean = window.mean()
        close_std = window.std()
        
        # Избегаем деления на ноль
        if close_std == 0:
            close_std = 1e-10
            
        norm_close = (window - close_mean) / close_std
        patterns.append(norm_close.values)
        valid_indices.append(i)

    return np.array(patterns), valid_indices, data

def cosine_similarity(a, b):
    """Косинусная схожесть без SciPy"""
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    # Защита от нулевых норм
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0
        
    return dot_product / (norm_a * norm_b)

def euclidean_similarity(a, b):
    """Схожесть на основе евклидова расстояния"""
    distance = np.linalg.norm(a - b)
    return 1 / (1 + distance)

def find_similar_patterns(current_pattern, historical_patterns):
    """Поиск похожих паттернов с комбинированной метрикой"""
    if len(historical_patterns) == 0:
        return np.array([])
        
    similarities = []
    for pattern in historical_patterns:
        # Проверка совпадения размеров
        if len(pattern) != len(current_pattern):
            continue
            
        cos_sim = cosine_similarity(current_pattern, pattern)
        euc_sim = euclidean_similarity(current_pattern, pattern)
        combined_sim = 0.7 * cos_sim + 0.3 * euc_sim
        similarities.append(combined_sim)

    return np.array(similarities)

def analyze_pattern_outcomes(data, pattern_indices, pattern_length):
    """Анализ последствий после выявленных паттернов"""
    outcomes = []
    for idx in pattern_indices:
        start_idx = idx + pattern_length
        end_idx = start_idx + pattern_length

        if end_idx < len(data) and start_idx < len(data):
            future_prices = data['Close'].iloc[start_idx:end_idx]
            
            if len(future_prices) == 0:
                continue
                
            current_close = data['Close'].iloc[idx + pattern_length - 1]
            max_price = future_prices.max()
            min_price = future_prices.min()

            outcome = {
                'max_change': (max_price - current_close) / current_close * 100,
                'min_change': (min_price - current_close) / current_close * 100,
                'final_change': (future_prices.iloc[-1] - current_close) / current_close * 100
            }
            outcomes.append(outcome)

    return pd.DataFrame(outcomes) if outcomes else pd.DataFrame()

def plot_candlestick(data, pattern_idx, timeframe):
    """Создание свечного графика с выделением паттерна"""
    try:
        start_idx = max(0, pattern_idx - PATTERN_LENGTH)
        end_idx = min(len(data), pattern_idx + PATTERN_LENGTH * 2)

        subset = data.iloc[start_idx:end_idx].copy()
        pattern_start = pattern_idx - start_idx
        pattern_end = pattern_start + PATTERN_LENGTH
        
        # Проверяем наличие необходимых колонок
        required_cols = ['SMA20', 'RSI', 'MACD', 'MACD_signal']
        for col in required_cols:
            if col not in subset.columns:
                print(f"Отсутствует колонка {col} для построения графика")
                return

        # Создаем график
        ap = [
            mpf.make_addplot(subset['SMA20'], color='blue', width=0.7),
            mpf.make_addplot(subset['RSI'], panel=1, color='purple', ylabel='RSI'),
            mpf.make_addplot(subset['MACD'], panel=2, color='teal', ylabel='MACD'),
            mpf.make_addplot(subset['MACD_signal'], panel=2, color='orange')
        ]

        fig, axes = mpf.plot(
            subset,
            type='candle',
            style='charles',
            title=f'{SYMBOL} | {TIMEFRAMES[timeframe]} | Паттерн на {subset.index[pattern_start].strftime("%Y-%m-%d")}',
            addplot=ap,
            figratio=(14, 8),
            volume=True,
            panel_ratios=(3, 1, 1, 1),
            returnfig=True,
            show_nontrading=False,
            fill_between=dict(
                y1=subset['MACD'].values,
                y2=subset['MACD_signal'].values,
                where=subset['MACD'] >= subset['MACD_signal'],
                color='lightgreen',
                alpha=0.3,
                panel=2
            )
        )

        # Выделяем область паттерна
        axes[0].axvspan(pattern_start, pattern_end, color='orange', alpha=0.3)

        # Добавляем линии для RSI
        axes[2].axhline(70, color='red', linestyle='--', alpha=0.3)
        axes[2].axhline(30, color='green', linestyle='--', alpha=0.3)

        plt.savefig(f'pattern_{timeframe}_{subset.index[pattern_start].strftime("%Y%m%d")}.png')
        plt.close()
    except Exception as e:
        print(f"Ошибка при построении свечного графика: {e}")

def plot_pattern_comparison(current_pattern, similar_patterns, similarities, timeframe):
    """Визуализация сравнения паттернов"""
    if len(similarities) == 0 or len(similar_patterns) == 0:
        print("Нет данных для сравнения паттернов")
        return

    try:
        plt.figure(figsize=(14, 8))

        # Сортировка по схожести
        sorted_indices = np.argsort(similarities)[::-1][:min(ANALYSIS_POINTS, len(similarities))]

        # Построение текущего паттерна
        plt.plot(current_pattern, 'r-', linewidth=3, label='Текущий паттерн')

        # Построение похожих паттернов
        for i, idx in enumerate(sorted_indices):
            if idx < len(similar_patterns):
                alpha = 0.8 - (i * 0.6 / min(ANALYSIS_POINTS, len(similarities)))
                plt.plot(similar_patterns[idx], 'g-', alpha=alpha,
                         label=f'Схожесть: {similarities[idx]:.2f}' if i == 0 else "")

        plt.title(f'Сравнение паттернов ({TIMEFRAMES[timeframe]})')
        plt.xlabel('Временной интервал')
        plt.ylabel('Нормализованное значение')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f'pattern_comparison_{timeframe}.png')
        plt.close()
    except Exception as e:
        print(f"Ошибка при сравнении паттернов: {e}")

def plot_outcomes_analysis(outcomes, timeframe):
    """Визуализация анализа результатов"""
    if outcomes.empty:
        print("Нет данных для анализа результатов")
        return

    try:
        plt.figure(figsize=(14, 10))

        # Гистограмма максимальных изменений
        plt.subplot(2, 2, 1)
        sns.histplot(outcomes['max_change'], kde=True, bins=15)
        plt.title('Распределение максимального роста')
        plt.xlabel('Процент изменения')

        # Гистограмма минимальных изменений
        plt.subplot(2, 2, 2)
        sns.histplot(outcomes['min_change'], kde=True, bins=15, color='orange')
        plt.title('Распределение максимального падения')
        plt.xlabel('Процент изменения')

        # Точечный график взаимосвязи
        plt.subplot(2, 2, 3)
        plt.scatter(outcomes['max_change'], outcomes['min_change'], alpha=0.6)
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
    except Exception as e:
        print(f"Ошибка при анализе результатов: {e}")

def main():
    results = {}

    for timeframe, tf_name in TIMEFRAMES.items():
        print(f"\nАнализ таймфрейма: {tf_name}")

        # 1. Загрузка данных
        data = download_data(SYMBOL, timeframe)
        if data.empty:
            print(f"Не удалось загрузить данные для {SYMBOL} ({timeframe})")
            continue

        # 2. Подготовка данных
        patterns, valid_indices, processed_data = preprocess_data(data, PATTERN_LENGTH)
        
        if len(patterns) < 2:
            print("Недостаточно данных для формирования паттернов")
            continue
            
        # Выбираем последний полный паттерн
        if len(patterns) < PATTERN_LENGTH:
            current_pattern = patterns[-1]
        else:
            current_pattern = patterns[-PATTERN_LENGTH]

        # 3. Поиск похожих паттернов
        similarities = find_similar_patterns(current_pattern, patterns[:-1])  # Исключаем текущий
        
        if len(similarities) == 0:
            print("Не найдено схожих паттернов")
            continue

        # 4. Выбор наиболее похожих паттернов
        top_indices = np.argsort(similarities)[::-1][:min(ANALYSIS_POINTS, len(similarities))]
        top_similarities = similarities[top_indices]

        print(f"\nНаиболее похожие паттерны (схожесть):")
        for i, sim in zip(top_indices, top_similarities):
            if i < len(valid_indices):
                print(f"- {processed_data.index[valid_indices[i]].strftime('%Y-%m-%d')}: {sim:.4f}")

        # 5. Анализ результатов
        pattern_indices = [valid_indices[i] for i in top_indices if i < len(valid_indices)]
        outcomes = analyze_pattern_outcomes(processed_data, pattern_indices, PATTERN_LENGTH)

        if not outcomes.empty:
            print("\nСредние результаты после выявленных паттернов:")
            print(f"Максимальный рост: {outcomes['max_change'].mean():.2f}%")
            print(f"Максимальное падение: {outcomes['min_change'].mean():.2f}%")
            print(f"Финальное изменение: {outcomes['final_change'].mean():.2f}%")

        # 6. Сохранение графиков
        try:
            if valid_indices:
                plot_candlestick(processed_data, valid_indices[-1], timeframe)
            plot_pattern_comparison(current_pattern, patterns, similarities, timeframe)
            plot_outcomes_analysis(outcomes, timeframe)
        except Exception as e:
            print(f"Ошибка при построении графиков: {e}")

        # Сохранение результатов
        results[timeframe] = {
            'similarity_scores': top_similarities,
            'outcomes': outcomes.mean().to_dict() if not outcomes.empty else None
        }

    # 7. Сводный отчет
    print("\n\n=== Сводный отчет по всем таймфреймам ===")
    for timeframe, res in results.items():
        print(f"\n{TIMEFRAMES[timeframe]}:")
        if len(res['similarity_scores']) > 0:
            print(f"Средняя схожесть: {np.mean(res['similarity_scores']):.4f}")
        if res['outcomes']:
            for k, v in res['outcomes'].items():
                print(f"{k}: {v:.2f}%")
        else:
            print("Нет данных о результатах")

if __name__ == "__main__":
    main()