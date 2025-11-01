using System;
using Microsoft.ML;
using Microsoft.ML.Data;
using System.Collections.Generic;
using System.Globalization;

namespace lab1
{   //input data structure
    class FeedbackTrainingData
    {
        [LoadColumn(0)]
        [ColumnName("Label")] // ML.NET expects this name for classification
        public bool IsGood { get; set; }

        [LoadColumn(1)]
        public string FeedBackText { get; set; }
    }

    //Output data structure
    class FeedbackPrediction
    {
        [ColumnName("PredictedLabel")]
        public bool IsGood { get; set; }

        public float Score { get; set; }
    }


    class Program
    {
        static List<FeedbackTrainingData> trainingFeedbackData = new();
        static List<FeedbackTrainingData> testingFeedbackData = new();

        static void LoadTrainingData()
        {
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "This is good data", IsGood = true });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "This is bad", IsGood = false });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "This is Horrible", IsGood = false });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "This is Average", IsGood = true });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "This is Upto-mark", IsGood = true });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "This needs improvement", IsGood = false });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "I love this product", IsGood = true });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "This is amazing", IsGood = true });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "Terrible experience", IsGood = false });
            trainingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "Worst ever", IsGood = false });

        }

        static void LoadTestData()
        {
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "good", IsGood = true });
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "bad", IsGood = false });
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "Horrible", IsGood = false });
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "Average", IsGood = true });
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "Upto-mark", IsGood = true });
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "Brillant", IsGood = true });
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "Owesome", IsGood = true });
            testingFeedbackData.Add(new FeedbackTrainingData { FeedBackText = "improvement", IsGood = false });

        }

        static void Main(string[] args)
        {
            LoadTrainingData();

            var mlContext = new MLContext();

            IDataView dataView = mlContext.Data.LoadFromEnumerable(trainingFeedbackData);

            // Step 4 - Define the pipeline
            var pipeline = mlContext.Transforms.Text.FeaturizeText(
                    outputColumnName: "Features",
                    inputColumnName: nameof(FeedbackTrainingData.FeedBackText))
                .Append(mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                    labelColumnName: "Label",
                    featureColumnName: "Features"));


            var model = pipeline.Fit(dataView);

            LoadTestData();
            IDataView testDataView = mlContext.Data.LoadFromEnumerable(testingFeedbackData);

            var predictions = model.Transform(testDataView);
            var metrics = mlContext.BinaryClassification.Evaluate(predictions, labelColumnName: "Label");

            Console.WriteLine($"✅ Model Accuracy: {metrics.Accuracy:P2}");
            Console.ReadLine();
            // Make a single prediction

            //step -7 use the model
            string strcount = "Y";
            while (strcount == "Y")
            {

                Console.WriteLine("\nPlease enter feedback text:");
                string feedBackText = Console.ReadLine().ToString();

                // 🔥 FIX: use CreatePredictionEngine instead of MakePredictionFunction
                var predictionEngine = mlContext.Model.CreatePredictionEngine<FeedbackTrainingData, FeedbackPrediction>(model);

                var feedbackInput = new FeedbackTrainingData { FeedBackText = feedBackText };
                var feedbackPredicted = predictionEngine.Predict(feedbackInput);

                Console.WriteLine($"\nPredicted as Good Feedback: {feedbackPredicted.IsGood}");
                Console.WriteLine($"Confidence Score: {feedbackPredicted.Score}");
                
            }
            Console.ReadLine();
        }
    }
}
