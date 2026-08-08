using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Text;

namespace KMeansClustringEx.Models
{
    public class CustomerClusterPrediction
    {
        [ColumnName("PredictedLabel")]
        public uint PredictedClusterId { get; set; }
        public float[] Score { get; set; }
    }

}
