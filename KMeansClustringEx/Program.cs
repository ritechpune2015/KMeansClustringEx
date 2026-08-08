using KMeansClustringEx.Models;
using Microsoft.ML;

MLContext mlContext = new MLContext();
IDataView data = mlContext.Data.LoadFromTextFile<CustomerData>(@"d:\CustomerSegmentation.csv",
    hasHeader: true,
    separatorChar: ',');

var pipeline =mlContext.Transforms.Concatenate(
        "Features",
        nameof(CustomerData.Age),
        nameof(CustomerData.Income),
        nameof(CustomerData.PurchaseFrequency),
        nameof(CustomerData.TotalPurchase)).Append(
            mlContext.Transforms.NormalizeMinMax("Features"))
        .Append(mlContext.Clustering.Trainers.KMeans(
        featureColumnName: "Features",
        numberOfClusters: 2));

var model = pipeline.Fit(data);

var predictionEngine =mlContext.Model.CreatePredictionEngine<CustomerData,
        CustomerClusterPrediction>(model);

var customer = new CustomerData
{
    CustomerId = "C100",
    Age = 50,
    Income = 100000,
    PurchaseFrequency = 20,
    TotalPurchase = 120000
};

var prediction = predictionEngine.Predict(customer);
Console.WriteLine($"Customer belongs to Cluster: {prediction.PredictedClusterId}");

Console.WriteLine("Scores:");

foreach (var score in prediction.Score)
{
    Console.WriteLine(score);
}

var metrics = mlContext.Clustering.Evaluate(model.Transform(data),scoreColumnName: "Score", featureColumnName: "Features");

Console.WriteLine($"Average Distance: {metrics.AverageDistance}");
Console.WriteLine($"Davies-Bouldin Index: {metrics.DaviesBouldinIndex}");

