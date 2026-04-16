// ============================================================================
// Прогнозирование уровня дохода на основе демографических данных
// с использованием библиотеки ML.NET (Microsoft Machine Learning for .NET)
// ============================================================================
//
// Задача: бинарная классификация — по набору признаков (возраст, образование,
// род занятий и т.д.) предсказать, превышает ли годовой доход человека $50 000.
//
// Датасет: Adult Census Income (UCI Machine Learning Repository).
// Каждая строка CSV-файла описывает одного человека: его демографические
// характеристики и целевую метку — доход <=50K или >50K.
//
// Что делает программа:
//   1. Загружает данные из CSV-файла
//   2. Проводит исследовательский анализ (EDA)
//   3. Разделяет данные на обучающую и тестовую выборки
//   4. Строит пайплайн предобработки (нормализация, кодирование)
//   5. Обучает и сравнивает несколько моделей классификации
//   6. Оценивает лучшую модель на тестовых данных
//   7. Делает предсказания на новых примерах
// ============================================================================

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace IncomePrediction
{
    class Program
    {
        // ====================================================================
        // ПУТЬ К ФАЙЛУ С ДАННЫМИ
        // ====================================================================
        // CSV-файл лежит в подпапке Data рядом с исполняемым файлом.
        // При запуске из Visual Studio рабочая директория — папка проекта,
        // поэтому путь указывается относительно неё.
        private static string _dataPath = "Data/adult.csv";

        // ====================================================================
        // КЛАСС ВХОДНЫХ ДАННЫХ (Input Schema)
        // ====================================================================
        // Этот класс описывает ОДНУ СТРОКУ CSV-файла.
        // Атрибут [LoadColumn(N)] указывает, из какого столбца (начиная с 0)
        // ML.NET должен прочитать значение при загрузке файла.
        //
        // Типы полей:
        //   float  — для числовых столбцов (возраст, часы работы и т.д.)
        //   string — для категориальных (текстовых) столбцов (образование, пол)
        //
        // Важно: ML.NET работает преимущественно с типом float для чисел.
        // Даже если в CSV целые числа, мы объявляем их как float.
        // ====================================================================
        public class AdultData
        {
            [LoadColumn(0)]
            public float Age { get; set; }              // Возраст

            [LoadColumn(1)]
            public string? Workclass { get; set; }      // Тип занятости (Private, Self-emp, Gov...)

            [LoadColumn(2)]
            public float Fnlwgt { get; set; }           // Статистический вес записи (не используем)

            [LoadColumn(3)]
            public string? Education { get; set; }      // Уровень образования (Bachelors, HS-grad...)

            [LoadColumn(4)]
            public float EducationNum { get; set; }     // Числовой код уровня образования

            [LoadColumn(5)]
            public string? MaritalStatus { get; set; }  // Семейное положение

            [LoadColumn(6)]
            public string? Occupation { get; set; }     // Род занятий

            [LoadColumn(7)]
            public string? Relationship { get; set; }   // Роль в семье (Husband, Wife, Own-child...)

            [LoadColumn(8)]
            public string? Race { get; set; }           // Раса

            [LoadColumn(9)]
            public string? Sex { get; set; }            // Пол (Male / Female)

            [LoadColumn(10)]
            public float CapitalGain { get; set; }      // Прирост капитала ($)

            [LoadColumn(11)]
            public float CapitalLoss { get; set; }      // Потери капитала ($)

            [LoadColumn(12)]
            public float HoursPerWeek { get; set; }     // Количество рабочих часов в неделю

            [LoadColumn(13)]
            public string? NativeCountry { get; set; }  // Страна происхождения

            [LoadColumn(14)]
            public string Income { get; set; } = string.Empty;  // Целевая переменная: "<=50K" или ">50K"
        }

        // ====================================================================
        // ВСПОМОГАТЕЛЬНЫЙ КЛАСС ДЛЯ ПРЕОБРАЗОВАНИЯ МЕТКИ
        // ====================================================================
        // ML.NET ожидает, что целевая переменная (Label) для бинарной
        // классификации будет типа bool (true/false).
        // Исходные данные содержат строки "<=50K" и ">50K", поэтому нам
        // нужен промежуточный класс, куда мы запишем преобразованное значение.
        //
        // Атрибут [ColumnName("Label")] говорит ML.NET, что это поле
        // является целевой переменной для обучения модели.
        // ====================================================================
        public class AdultDataWithBoolLabel
        {
            [ColumnName("Label")]
            public bool Label { get; set; }
        }

        // ====================================================================
        // КЛАСС РЕЗУЛЬТАТА ПРЕДСКАЗАНИЯ (Output Schema)
        // ====================================================================
        // После обучения модель возвращает объект этого типа.
        //
        // PredictedLabel — итоговое предсказание (true = >50K, false = <=50K).
        //   Имя "PredictedLabel" — стандартное имя, которое ML.NET
        //   присваивает столбцу с предсказанной меткой.
        //
        // Probability — вероятность положительного класса (от 0.0 до 1.0).
        //   Например, 0.85 означает: «модель на 85% уверена, что доход >50K».
        //
        // Score — «сырое» значение до преобразования в вероятность
        //   (логит, или расстояние до решающей границы).
        // ====================================================================
        public class AdultPrediction
        {
            [ColumnName("PredictedLabel")]
            public bool PredictedIncome { get; set; }

            public float Probability { get; set; }

            public float Score { get; set; }
        }

        // ====================================================================
        // КЛАСС ДЛЯ АНАЛИЗА МАТРИЦЫ ОШИБОК
        // ====================================================================
        // Используется при оценке качества модели: сопоставляем фактическую
        // метку (Label) с предсказанной (PredictedLabel).
        // ====================================================================
        public class IncomeWithPrediction
        {
            public bool Label { get; set; }

            [ColumnName("PredictedLabel")]
            public bool PredictedIncome { get; set; }

            public float Probability { get; set; }
        }

        // ====================================================================
        // ТОЧКА ВХОДА — МЕТОД MAIN
        // ====================================================================
        static void Main(string[] args)
        {
            Console.WriteLine("====================================================");
            Console.WriteLine("  Прогнозирование дохода (>50K / <=50K) с ML.NET");
            Console.WriteLine("====================================================\n");

            // ================================================================
            // ШАГ 1. Создание MLContext
            // ================================================================
            // MLContext — главный объект ML.NET. Через него мы загружаем данные,
            // создаём трансформации, обучаем модели и делаем предсказания.
            //
            // Параметр seed: 42 фиксирует генератор случайных чисел, чтобы
            // результаты были воспроизводимы при каждом запуске программы.
            // ================================================================
            var mlContext = new MLContext(seed: 42);

            try
            {
                // ============================================================
                // ШАГ 2. Загрузка данных из CSV
                // ============================================================
                // LoadFromTextFile<T>() читает текстовый файл и превращает
                // каждую строку в объект типа T (у нас — AdultData).
                //
                // Параметры:
                //   hasHeader: true   — первая строка файла содержит заголовки
                //   separatorChar     — символ-разделитель столбцов (запятая)
                //   allowQuoting      — разрешить значения в кавычках
                //   trimWhitespace    — убрать лишние пробелы вокруг значений
                //
                // Результат — IDataView: «ленивое» представление таблицы данных.
                // Данные не загружаются целиком в память, а читаются по мере
                // необходимости (как LINQ-запрос к базе данных).
                // ============================================================
                Console.WriteLine("Шаг 2: Загрузка данных из CSV-файла...");

                IDataView data = mlContext.Data.LoadFromTextFile<AdultData>(
                    path: _dataPath,
                    hasHeader: true,
                    separatorChar: ',',
                    allowQuoting: true,
                    trimWhitespace: true);

                Console.WriteLine($"  Файл загружен: {_dataPath}\n");

                // ============================================================
                // ШАГ 3. Исследовательский анализ данных (EDA)
                // ============================================================
                // Прежде чем строить модель, полезно понять структуру данных:
                //   — сколько записей в наборе;
                //   — каковы минимумы, максимумы и средние числовых признаков;
                //   — как распределена целевая переменная (баланс классов).
                //
                // CreateEnumerable<T>() преобразует IDataView в обычную
                // коллекцию C#-объектов, с которой удобно работать через LINQ.
                // ============================================================
                Console.WriteLine("Шаг 3: Исследовательский анализ данных (EDA)...");

                var dataList = mlContext.Data
                    .CreateEnumerable<AdultData>(data, reuseRowObject: false)
                    .ToList();

                Console.WriteLine($"  Всего записей в датасете: {dataList.Count}");

                // --- Статистика числовых признаков ---
                Console.WriteLine("\n  Статистика числовых признаков:");
                Console.WriteLine($"    Age (Возраст):            " +
                    $"min={dataList.Min(x => x.Age)}, " +
                    $"max={dataList.Max(x => x.Age)}, " +
                    $"avg={dataList.Average(x => x.Age):F2}");
                Console.WriteLine($"    EducationNum (Лет обуч.): " +
                    $"min={dataList.Min(x => x.EducationNum)}, " +
                    $"max={dataList.Max(x => x.EducationNum)}, " +
                    $"avg={dataList.Average(x => x.EducationNum):F2}");
                Console.WriteLine($"    HoursPerWeek (Часов/нед): " +
                    $"min={dataList.Min(x => x.HoursPerWeek)}, " +
                    $"max={dataList.Max(x => x.HoursPerWeek)}, " +
                    $"avg={dataList.Average(x => x.HoursPerWeek):F2}");

                // --- Баланс классов целевой переменной ---
                // Важно знать, сбалансированы ли классы. Если 90% записей —
                // "<=50K", модель может просто всегда предсказывать "<=50K"
                // и получить 90% точности, ничего не выучив.
                var incomeGroups = dataList
                    .GroupBy(x => x.Income.Trim())
                    .Select(g => new { Income = g.Key, Count = g.Count() });

                Console.WriteLine("\n  Распределение целевой переменной (Income):");
                foreach (var group in incomeGroups)
                {
                    double pct = (double)group.Count / dataList.Count * 100;
                    Console.WriteLine($"    {group.Income}: {group.Count} ({pct:F2}%)");
                }

                // ============================================================
                // ШАГ 4. Разделение на обучающую и тестовую выборки
                // ============================================================
                // Модель обучается на обучающей выборке (train), а качество
                // проверяется на тестовой (test), которую модель НЕ видела
                // при обучении. Это защищает от переобучения (overfitting).
                //
                // testFraction: 0.2 — 20% данных уходят в тест, 80% — в обучение.
                // ============================================================
                Console.WriteLine("\nШаг 4: Разделение данных (80% train / 20% test)...");

                var splitData = mlContext.Data.TrainTestSplit(data, testFraction: 0.2);
                IDataView trainData = splitData.TrainSet;
                IDataView testData = splitData.TestSet;

                Console.WriteLine("  Данные разделены.\n");

                // ============================================================
                // ШАГ 5. Создание пайплайна обработки данных
                // ============================================================
                // «Пайплайн» (pipeline) — это цепочка последовательных
                // преобразований, которые применяются к данным перед подачей
                // в алгоритм обучения. Каждый шаг берёт на вход результат
                // предыдущего и добавляет/изменяет столбцы.
                //
                // Основные виды преобразований:
                //
                // 1) CustomMapping — произвольная пользовательская функция.
                //    Здесь мы превращаем строку ">50K"/"<=50K" в bool.
                //
                // 2) NormalizeMinMax — приводит числовой столбец к диапазону
                //    [0, 1]. Например, если возраст от 17 до 90, то 17→0, 90→1.
                //    Нормализация помогает алгоритмам, чувствительным к масштабу
                //    признаков (линейная регрессия, SVM и др.).
                //
                // 3) OneHotEncoding — кодирование категориальных признаков.
                //    Для каждого уникального значения создаётся отдельный
                //    бинарный столбец (0 или 1). Например, «Sex» с двумя
                //    значениями (Male, Female) превращается в два столбца:
                //    Sex_Male=[0 или 1], Sex_Female=[0 или 1].
                //
                // 4) Concatenate — объединяет несколько столбцов в один
                //    вектор признаков "Features". Алгоритмы ML.NET ожидают
                //    единственный столбец "Features" на входе.
                // ============================================================
                Console.WriteLine("Шаг 5: Создание пайплайна обработки данных...");

                var dataProcessPipeline =
                    // --- 5а. Преобразование целевой переменной ---
                    // Исходный столбец Income содержит текст. Нам нужен bool.
                    // CustomMapping принимает лямбда-функцию, которая для
                    // каждой строки данных вычисляет значение Label.
                    mlContext.Transforms.CustomMapping<AdultData, AdultDataWithBoolLabel>(
                        (input, output) =>
                        {
                            // Trim() убирает пробелы вокруг значения на случай,
                            // если в CSV есть лишние пробелы после запятой.
                            output.Label = input.Income.Trim() == ">50K";
                        },
                        contractName: "IncomeMapping")

                    // --- 5б. Нормализация числовых признаков ---
                    // Min-Max нормализация: (значение - min) / (max - min)
                    // Результат всегда в диапазоне [0, 1].
                    .Append(mlContext.Transforms.NormalizeMinMax("Age"))
                    .Append(mlContext.Transforms.NormalizeMinMax("EducationNum"))
                    .Append(mlContext.Transforms.NormalizeMinMax("HoursPerWeek"))

                    // --- 5в. One-Hot кодирование категориальных признаков ---
                    // Каждый текстовый столбец превращается в набор бинарных
                    // столбцов. Имя результата задаём с суффиксом "Encoded".
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "WorkclassEncoded", "Workclass"))
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "EducationEncoded", "Education"))
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "MaritalStatusEncoded", "MaritalStatus"))
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "OccupationEncoded", "Occupation"))
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "RelationshipEncoded", "Relationship"))
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "RaceEncoded", "Race"))
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "SexEncoded", "Sex"))
                    .Append(mlContext.Transforms.Categorical.OneHotEncoding(
                        "NativeCountryEncoded", "NativeCountry"))

                    // --- 5г. Объединение всех признаков в один вектор ---
                    // ML.NET требует, чтобы все входные признаки были собраны
                    // в единый столбец "Features" типа Vector<float>.
                    // Сюда попадают и нормализованные числовые столбцы,
                    // и закодированные категориальные столбцы.
                    .Append(mlContext.Transforms.Concatenate("Features",
                        // Числовые признаки (уже нормализованные):
                        "Age", "EducationNum", "HoursPerWeek",
                        // Числовые признаки (без нормализации):
                        "CapitalGain", "CapitalLoss",
                        // Категориальные признаки (после One-Hot):
                        "WorkclassEncoded", "EducationEncoded",
                        "MaritalStatusEncoded", "OccupationEncoded",
                        "RelationshipEncoded", "RaceEncoded",
                        "SexEncoded", "NativeCountryEncoded"));

                Console.WriteLine("  Пайплайн создан.\n");

                // ============================================================
                // ШАГ 6. Обучение и сравнение нескольких моделей
                // ============================================================
                // Мы попробуем три разных алгоритма бинарной классификации
                // и выберем лучший по метрике Accuracy (доля правильных ответов).
                //
                // Алгоритмы:
                //
                // 1) SDCA Logistic Regression (Стохастический градиентный спуск)
                //    Линейная модель. Быстрая, хорошо работает на больших данных.
                //    Предполагает линейную разделимость классов.
                //
                // 2) FastTree (Быстрые деревья решений, вариант градиентного
                //    бустинга). Строит ансамбль деревьев решений. Хорошо
                //    улавливает нелинейные зависимости, но может переобучиться.
                //
                // 3) LBFGS Logistic Regression (логистическая регрессия с L-BFGS)
                //    Ещё одна линейная модель. Использует метод оптимизации
                //    L-BFGS (Limited-memory Broyden–Fletcher–Goldfarb–Shanno).
                //    Входит в базовый пакет ML.NET.
                //
                // Для каждого алгоритма мы:
                //   a) добавляем его в конец пайплайна предобработки;
                //   b) вызываем Fit() для обучения;
                //   c) вызываем Evaluate() для оценки на обучающей выборке;
                //   d) сохраняем результат, если он лучший.
                // ============================================================
                Console.WriteLine("Шаг 6: Обучение и сравнение моделей...\n");

                // Словарь «название алгоритма → обучающий алгоритм (estimator)»
                var trainers = new Dictionary<string, IEstimator<ITransformer>>
                {
                    ["SDCA Logistic Regression"] =
                        mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(),

                    ["FastTree"] =
                        mlContext.BinaryClassification.Trainers.FastTree(),

                    ["LBFGS Logistic Regression"] =
                        mlContext.BinaryClassification.Trainers.LbfgsLogisticRegression()
                };

                // Переменные для хранения лучшей модели
                ITransformer? bestModel = null;
                string bestModelName = "";
                double bestAccuracy = 0;

                foreach (var trainer in trainers)
                {
                    Console.WriteLine($"  --- {trainer.Key} ---");

                    // Собираем полный пайплайн: предобработка + алгоритм
                    var fullPipeline = dataProcessPipeline.Append(trainer.Value);

                    // Засекаем время обучения
                    var stopwatch = Stopwatch.StartNew();

                    // Fit() — запуск обучения. Модель «подгоняется» (fit)
                    // под обучающие данные: подбирает веса/параметры так,
                    // чтобы минимизировать ошибку на обучающей выборке.
                    //
                    // Результат — ITransformer: обученная модель, которую
                    // можно применять для предсказаний на новых данных.
                    var model = fullPipeline.Fit(trainData);

                    stopwatch.Stop();
                    Console.WriteLine($"    Время обучения: {stopwatch.ElapsedMilliseconds / 1000.0:F2} сек");

                    // Оцениваем модель на обучающей выборке (для быстрого сравнения)
                    var trainPredictions = model.Transform(trainData);
                    var trainMetrics = mlContext.BinaryClassification.Evaluate(trainPredictions);

                    Console.WriteLine($"    Accuracy (train): {trainMetrics.Accuracy:F4}");
                    Console.WriteLine($"    AUC (train):      {trainMetrics.AreaUnderRocCurve:F4}");
                    Console.WriteLine();

                    // Запоминаем лучшую модель
                    if (trainMetrics.Accuracy > bestAccuracy)
                    {
                        bestAccuracy = trainMetrics.Accuracy;
                        bestModel = model;
                        bestModelName = trainer.Key;
                    }
                }

                Console.WriteLine($"  Лучшая модель: {bestModelName} " +
                    $"(Accuracy на train = {bestAccuracy:F4})\n");

                // ============================================================
                // ШАГ 7. Оценка лучшей модели на ТЕСТОВОЙ выборке
                // ============================================================
                // Метрики на обучающей выборке завышены (модель «видела» эти
                // данные). Честная оценка — только на тестовой выборке.
                //
                // Основные метрики бинарной классификации:
                //
                // Accuracy — доля правильных предсказаний (TP+TN) / (TP+TN+FP+FN).
                //   Легко интерпретируется, но может вводить в заблуждение
                //   при несбалансированных классах.
                //
                // AUC (Area Under ROC Curve) — площадь под ROC-кривой.
                //   Показывает способность модели различать классы.
                //   1.0 = идеально, 0.5 = случайное угадывание.
                //
                // F1 Score — гармоническое среднее Precision и Recall.
                //   Полезно, когда важны и точность, и полнота.
                //
                // Precision (Точность) — из всех, кого модель назвала ">50K",
                //   какая доля действительно имеет доход >50K.
                //
                // Recall (Полнота) — из всех реально имеющих доход >50K,
                //   какую долю модель нашла.
                // ============================================================
                Console.WriteLine("Шаг 7: Оценка лучшей модели на тестовой выборке...\n");

                // Transform() — применяем обученную модель к тестовым данным,
                // получаем таблицу с добавленными столбцами предсказаний.
                var testPredictions = bestModel!.Transform(testData);

                // Evaluate() — вычисляет стандартные метрики бинарной классификации.
                var testMetrics = mlContext.BinaryClassification.Evaluate(testPredictions);

                Console.WriteLine("  Метрики на тестовой выборке:");
                Console.WriteLine($"    Accuracy:            {testMetrics.Accuracy:F4}");
                Console.WriteLine($"    AUC:                 {testMetrics.AreaUnderRocCurve:F4}");
                Console.WriteLine($"    F1 Score:            {testMetrics.F1Score:F4}");
                Console.WriteLine($"    Positive Precision:  {testMetrics.PositivePrecision:F4}");
                Console.WriteLine($"    Positive Recall:     {testMetrics.PositiveRecall:F4}");
                Console.WriteLine($"    Negative Precision:  {testMetrics.NegativePrecision:F4}");
                Console.WriteLine($"    Negative Recall:     {testMetrics.NegativeRecall:F4}");

                // --- Матрица ошибок (Confusion Matrix) ---
                // Матрица ошибок показывает 4 типа результатов:
                //
                //   TP (True Positive)  — модель сказала >50K, и это правда
                //   FP (False Positive) — модель сказала >50K, но это <=50K (ложная тревога)
                //   TN (True Negative)  — модель сказала <=50K, и это правда
                //   FN (False Negative) — модель сказала <=50K, но на самом деле >50K (пропуск)
                //
                // Идеальная модель: FP=0 и FN=0 (нет ошибок).
                var predictionResults = mlContext.Data
                    .CreateEnumerable<IncomeWithPrediction>(testPredictions, reuseRowObject: false)
                    .ToList();

                int tp = predictionResults.Count(p => p.Label == true && p.PredictedIncome == true);
                int fp = predictionResults.Count(p => p.Label == false && p.PredictedIncome == true);
                int tn = predictionResults.Count(p => p.Label == false && p.PredictedIncome == false);
                int fn = predictionResults.Count(p => p.Label == true && p.PredictedIncome == false);

                Console.WriteLine("\n  Матрица ошибок (Confusion Matrix):");
                Console.WriteLine("             | Predicted <=50K | Predicted >50K |");
                Console.WriteLine("  -----------|-----------------|----------------|");
                Console.WriteLine($"  Actual <=50K |      {tn,-11} |      {fp,-10} |");
                Console.WriteLine($"  Actual >50K  |      {fn,-11} |      {tp,-10} |");
                Console.WriteLine();

                // ============================================================
                // ШАГ 8. Предсказания на новых примерах
                // ============================================================
                // После обучения модель можно использовать для предсказаний
                // на совершенно новых данных, которых не было ни в обучающей,
                // ни в тестовой выборке.
                //
                // PredictionEngine — обёртка ML.NET для удобного предсказания
                // по одному объекту. Принимает объект входного типа (AdultData)
                // и возвращает объект выходного типа (AdultPrediction).
                //
                // Примечание: PredictionEngine НЕ потокобезопасен.
                // Для веб-приложений используйте PredictionEnginePool.
                // ============================================================
                Console.WriteLine("Шаг 8: Предсказания на новых примерах...\n");

                var predictionEngine = mlContext.Model
                    .CreatePredictionEngine<AdultData, AdultPrediction>(bestModel);

                // --- Пример 1: высокооплачиваемый специалист ---
                var example1 = new AdultData
                {
                    Age = 45,
                    Workclass = "Private",
                    Education = "Bachelors",
                    EducationNum = 13,
                    MaritalStatus = "Married-civ-spouse",
                    Occupation = "Exec-managerial",
                    Relationship = "Husband",
                    Race = "White",
                    Sex = "Male",
                    CapitalGain = 15000,
                    CapitalLoss = 0,
                    HoursPerWeek = 60,
                    NativeCountry = "United-States"
                };

                var result1 = predictionEngine.Predict(example1);

                Console.WriteLine("  Пример 1: Руководитель, 45 лет, высшее образование");
                Console.WriteLine($"    Предсказание:       {(result1.PredictedIncome ? ">50K" : "<=50K")}");
                Console.WriteLine($"    Вероятность >50K:    {result1.Probability:P2}");
                Console.WriteLine();

                // --- Пример 2: начинающий работник ---
                var example2 = new AdultData
                {
                    Age = 25,
                    Workclass = "Private",
                    Education = "HS-grad",
                    EducationNum = 9,
                    MaritalStatus = "Never-married",
                    Occupation = "Handlers-cleaners",
                    Relationship = "Not-in-family",
                    Race = "White",
                    Sex = "Female",
                    CapitalGain = 0,
                    CapitalLoss = 0,
                    HoursPerWeek = 35,
                    NativeCountry = "United-States"
                };

                var result2 = predictionEngine.Predict(example2);

                Console.WriteLine("  Пример 2: Рабочий, 25 лет, среднее образование");
                Console.WriteLine($"    Предсказание:       {(result2.PredictedIncome ? ">50K" : "<=50K")}");
                Console.WriteLine($"    Вероятность >50K:    {result2.Probability:P2}");
                Console.WriteLine();

                // --- Пример 3: опытный специалист с учёной степенью ---
                var example3 = new AdultData
                {
                    Age = 52,
                    Workclass = "Self-emp-not-inc",
                    Education = "Masters",
                    EducationNum = 14,
                    MaritalStatus = "Married-civ-spouse",
                    Occupation = "Prof-specialty",
                    Relationship = "Husband",
                    Race = "White",
                    Sex = "Male",
                    CapitalGain = 5000,
                    CapitalLoss = 0,
                    HoursPerWeek = 50,
                    NativeCountry = "United-States"
                };

                var result3 = predictionEngine.Predict(example3);

                Console.WriteLine("  Пример 3: Самозанятый, 52 года, магистратура");
                Console.WriteLine($"    Предсказание:       {(result3.PredictedIncome ? ">50K" : "<=50K")}");
                Console.WriteLine($"    Вероятность >50K:    {result3.Probability:P2}");
                Console.WriteLine();

                Console.WriteLine("====================================================");
                Console.WriteLine("  Работа программы завершена.");
                Console.WriteLine("====================================================");
            }
            catch (Exception ex)
            {
                // Обработка ошибок: выводим сообщение и стек вызовов,
                // чтобы было проще найти причину проблемы.
                Console.WriteLine($"\nОшибка: {ex.Message}");
                Console.WriteLine(ex.StackTrace);
            }

            Console.WriteLine("\nНажмите любую клавишу для завершения...");
            Console.ReadKey();
        }
    }
}