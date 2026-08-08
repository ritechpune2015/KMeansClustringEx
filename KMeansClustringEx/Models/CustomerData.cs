using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Text;

namespace KMeansClustringEx.Models
{
    public class CustomerData
    {

        [LoadColumn(0)]
        public string CustomerId { get; set; }

        [LoadColumn(1)]
        public float Age { get; set; }

        [LoadColumn(2)]
        public float Income { get; set; }

        [LoadColumn(3)]
        public float PurchaseFrequency { get; set; }

        [LoadColumn(4)]
        public float TotalPurchase { get; set; }

    }
}
