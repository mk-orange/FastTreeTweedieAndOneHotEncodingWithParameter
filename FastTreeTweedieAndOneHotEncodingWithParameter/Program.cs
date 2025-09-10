using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

// Data model for raw input data
public class OneHotInput
{
    [LoadColumn(0)]
    public string Date { get; set; }
    
    [LoadColumn(1)]
    public string BikeType { get; set; }
    
    [LoadColumn(2)]
    public string ElectricStatus { get; set; }
    
    [LoadColumn(3)]
    public float TotalRentals { get; set; }
    
    [LoadColumn(4)]
    public float IsHoliday { get; set; }
    
    [LoadColumn(5)] // Add Temperature column
    public float Temperature { get; set; }

    [LoadColumn(6)]
    public float Lag_1 { get; set; }

    [LoadColumn(7)]
    public float RollingAverage_7 { get; set; }
}

// Data model for prediction output
public class RegressionPrediction
{
    public float Score { get; set; }
}

// Helper class for managing the rolling average
public class RollingAverageUpdater
{
    private readonly Queue<float> _window;
    private readonly int _windowSize;

    public RollingAverageUpdater(int windowSize, IEnumerable<float> initialData)
    {
        _windowSize = windowSize;
        _window = new Queue<float>(initialData.Take(windowSize));
    }

    public float GetAverage()
    {
        if (_window.Count == 0) return 0f;
        return _window.Average();
    }

    public void Update(float newDataPoint)
    {
        if (_window.Count >= _windowSize)
        {
            _window.Dequeue();
        }
        _window.Enqueue(newDataPoint);
    }
}

public class Program
{
    private static readonly string _dataPath = Path.Combine(Environment.CurrentDirectory, "Data", "bike-rentals.csv");
    private static readonly int _rollingWindowSize = 7;

    public static void Main(string[] args)
    {
        var mlContext = new MLContext();

        // Load and preprocess data
        var rawData = LoadAndPrepareData(mlContext);

        // Train the model
        var trainedModel = TrainModel(mlContext, rawData);

        // Create the prediction engine
        var predictionEngine = mlContext.Model.CreatePredictionEngine<OneHotInput, RegressionPrediction>(trainedModel);

        // Perform recursive forecasting for Mountain Electric bikes
        Console.WriteLine("Forecasting Mountain Electric bike rentals for the next 7 days:");
        var forecasts = ForecastRecursive(predictionEngine, rawData, 7, "Mountain", "Electric");

        for (int i = 0; i < forecasts.Count; i++)
        {
            Console.WriteLine($"Day {i + 1}: {forecasts[i]:F0}");
        }
    }

    // Loads and prepares the data for training
    private static List<OneHotInput> LoadAndPrepareData(MLContext mlContext)
    {
        var dataView = mlContext.Data.LoadFromTextFile<OneHotInput>(_dataPath, hasHeader: true, separatorChar: ',');

        // Use CreateEnumerable instead of GetEnumerable
        var rawData = mlContext.Data.CreateEnumerable<OneHotInput>(dataView, reuseRowObject: false)
            .ToList();

        // Add lag and rolling average features to the raw data
        for (int i = _rollingWindowSize; i < rawData.Count; i++)
        {
            rawData[i].Lag_1 = rawData[i - 1].TotalRentals;
            rawData[i].RollingAverage_7 = rawData.GetRange(i - _rollingWindowSize, _rollingWindowSize).Average(d => d.TotalRentals);
        }

        // Return data from the first full window
        return rawData.Skip(_rollingWindowSize).ToList();
    }

    // Builds and trains the FastTreeTweedie model
    private static ITransformer TrainModel(MLContext mlContext, List<OneHotInput> trainingData)
    {
        var trainingDataView = mlContext.Data.LoadFromEnumerable(trainingData);

        // Define the OneHotEncoding and training pipeline
        var encodingPipeline = mlContext.Transforms.Categorical.OneHotEncoding(
            new[] {
                new InputOutputColumnPair("BikeTypeFeatures", nameof(OneHotInput.BikeType)),
                new InputOutputColumnPair("ElectricStatusFeatures", nameof(OneHotInput.ElectricStatus))
            }
        );

        var fullPipeline = encodingPipeline.Append(mlContext.Transforms.Concatenate(
            "Features",
            "BikeTypeFeatures",
            "ElectricStatusFeatures",
            nameof(OneHotInput.Lag_1),
            nameof(OneHotInput.RollingAverage_7),
            nameof(OneHotInput.IsHoliday),
            nameof(OneHotInput.Temperature) // Add Temperature here
        )).Append(mlContext.Regression.Trainers.FastTreeTweedie(
            labelColumnName: nameof(OneHotInput.TotalRentals),
            featureColumnName: "Features"
        ));

        // Train the model
        Console.WriteLine("Training the model...");
        var trainedModel = fullPipeline.Fit(trainingDataView);
        Console.WriteLine("Model training complete.");

        return trainedModel;
    }

    // Performs the recursive forecast for a specific bike type and electric status
    private static List<float> ForecastRecursive(PredictionEngine<OneHotInput, RegressionPrediction> predictionEngine, List<OneHotInput> rawData, int horizon, string bikeType, string electricStatus)
    {
        var forecasts = new List<float>();

        // Initialize state for the forecast loop
        var rollingAverageUpdater = new RollingAverageUpdater(_rollingWindowSize, rawData.Select(d => d.TotalRentals).Reverse().Take(_rollingWindowSize).Reverse());
        var lastKnownDate = DateTime.Parse(rawData.Last().Date);

        // This list simulates a real-world weather forecast
        var futureTemperatures = new List<float> { 20.1f, 21.5f, 19.8f, 18.3f, 17.5f, 16.9f, 18.0f };

        // Run the forecast loop
        for (int i = 0; i < horizon; i++)
        {
            // 1. Create the input object for the current forecast step
            var input = new OneHotInput
            {
                Date = lastKnownDate.AddDays(i + 1).ToString(),
                BikeType = bikeType,
                ElectricStatus = electricStatus,
                Lag_1 = i == 0 ? rawData.Last().TotalRentals : forecasts.Last(),
                RollingAverage_7 = rollingAverageUpdater.GetAverage(),
                IsHoliday = 0, // Assume no holidays during the forecast horizon for this example
                Temperature = futureTemperatures[i], // Use future temperature
                TotalRentals = 0 // The value being predicted
            };

            // 2. Make the prediction
            var prediction = predictionEngine.Predict(input);
            forecasts.Add(prediction.Score);

            // 3. Update the rolling window with the new prediction
            rollingAverageUpdater.Update(prediction.Score);
        }

        return forecasts;
    }
}
