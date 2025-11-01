// See https://aka.ms/new-console-template for more information
//Console.WriteLine("Hello, World!");

using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using System;

namespace MLApplication3
{
    public class FeedbackTraining
    {
        [ColumnName("Label")]  //---> Attributes
        public bool IsGood { get; set; }

        //[ColumnName("Features")]
        public string FeedBack { get; set; }
    }

    public class PredictFeedback : FeedbackTraining
    {
        [ColumnName("PredictedLabel")]
        public bool FeedbackOutput { get; set; }

    }


    class Program
    {

        static void Main(string[] args)
        {
            Console.WriteLine("this is the Appl for ML");

            //Step -1 Create a objec of ML Context 
            MLContext mLContext = new MLContext();

            //Step -2 Training the data 
            List<FeedbackTraining> feedbacks = new List<FeedbackTraining>();
            feedbacks.Add(new FeedbackTraining()
            {
                FeedBack = "This is good",
                IsGood = true,
            });
            feedbacks.Add(new FeedbackTraining()
            {
                FeedBack = "This is bad",
                IsGood = false
            });
            feedbacks.Add(new FeedbackTraining()
            {
                FeedBack = "This is great",
                IsGood = true
            });
            feedbacks.Add(new FeedbackTraining()
            {
                FeedBack = "This is owesome",
                IsGood = false

            });
            feedbacks.Add(new FeedbackTraining()
            {
                FeedBack = "This is horrible",
                IsGood = false
            });
            //Step -3 Convert the data into IDataView
            IDataView trainingDataView = mLContext.Data.LoadFromEnumerable(feedbacks);

            //Step -4 (Define you features through API, Lable through Attributes)
            var pipeplinefeature = mLContext.Transforms.Text.FeaturizeText(
                       outputColumnName: "Features",
                       inputColumnName: nameof(FeedbackTraining.FeedBack)
                       );

            //Step -5 Define Alogrithm
            var options = new SdcaLogisticRegressionBinaryTrainer.Options()
            {
                LabelColumnName = "Label",
                FeatureColumnName = "Features",
                MaximumNumberOfIterations = 6000,

            };

            var pipeLineAlogrithm = mLContext.BinaryClassification.Trainers.SdcaLogisticRegression(options);

            //step 6 - join the pipeline
            var pipelines = pipeplinefeature.Append(pipeLineAlogrithm);

            //step 7 -create model this is where the model is ready
            var model = pipelines.Fit(trainingDataView);
            

            Console.WriteLine("Model is ready Ask question");
            string str = Console.ReadLine();
            var testfeedback = new FeedbackTraining()
            {
                FeedBack = str,
            };
            var output = mLContext.Model.CreatePredictionEngine<FeedbackTraining, PredictFeedback>(model)
                .Predict(testfeedback);

            //Console.WriteLine(output.IsGood); //this is should be feedbackout beacuse  we are inherited
            Console.WriteLine(output.FeedbackOutput);
            Console.Read();

        }
    }

 }

