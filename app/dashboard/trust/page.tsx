"use client"

import { useState } from "react"
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from "recharts"
import { Loader2, Zap, Brain, CheckCircle, AlertCircle } from "lucide-react"

// Sample dataset
const SAMPLE_DATASET = [
  { age: 25, income: 50000, credit_score: 650, loan_amount: 10000, employed: 1, target: 0, gender: "M" },
  { age: 35, income: 80000, credit_score: 720, loan_amount: 15000, employed: 1, target: 1, gender: "F" },
  { age: 45, income: 120000, credit_score: 780, loan_amount: 20000, employed: 1, target: 1, gender: "M" },
  { age: 28, income: 45000, credit_score: 620, loan_amount: 8000, employed: 0, target: 0, gender: "F" },
  { age: 52, income: 150000, credit_score: 800, loan_amount: 25000, employed: 1, target: 1, gender: "M" },
  { age: 31, income: 55000, credit_score: 680, loan_amount: 12000, employed: 1, target: 0, gender: "F" },
  { age: 39, income: 95000, credit_score: 710, loan_amount: 18000, employed: 1, target: 1, gender: "M" },
  { age: 22, income: 35000, credit_score: 600, loan_amount: 5000, employed: 0, target: 0, gender: "F" },
  { age: 48, income: 110000, credit_score: 750, loan_amount: 22000, employed: 1, target: 1, gender: "M" },
  { age: 29, income: 48000, credit_score: 630, loan_amount: 9000, employed: 1, target: 0, gender: "F" },
]

// Utility functions for calculations
const calculateCorrelation = (x: number[], y: number[]) => {
  const n = x.length
  const sumX = x.reduce((a, b) => a + b, 0)
  const sumY = y.reduce((a, b) => a + b, 0)
  const sumXY = x.reduce((sum, val, i) => sum + val * y[i], 0)
  const sumX2 = x.reduce((sum, val) => sum + val * val, 0)
  const sumY2 = y.reduce((sum, val) => sum + val * val, 0)
  const numerator = n * sumXY - sumX * sumY
  const denominator = Math.sqrt((n * sumX2 - sumX * sumX) * (n * sumY2 - sumY * sumY))
  return denominator === 0 ? 0 : numerator / denominator
}

// Simplified model training and SHAP-like feature importance
const calculateFeatureImportance = (dataset: any[]) => {
  const features = Object.keys(dataset[0]).filter(k => k !== "target" && k !== "gender")
  const labels = dataset.map(d => d.target)
  const importance = features.map(f => {
    const values = dataset.map(d => d[f])
    const corr = calculateCorrelation(values, labels)
    return { feature: f, importance: Math.abs(corr) }
  })
  const sum = importance.reduce((a, b) => a + b.importance, 0)
  return importance.map(i => ({ ...i, importance: i.importance / sum }))
}

// Fairness metric: demographic parity by gender
const calculateFairnessScore = (dataset: any[]) => {
  const groups = Array.from(new Set(dataset.map(d => d.gender)))
  const approvals = groups.map(g => {
    const groupData = dataset.filter(d => d.gender === g)
    const rate = groupData.reduce((sum, d) => sum + d.target, 0) / groupData.length
    return rate
  })
  const maxRate = Math.max(...approvals)
  const minRate = Math.min(...approvals)
  return 1 - (maxRate - minRate) // higher = fairer
}

// Root cause: features with highest correlation to incorrect predictions
const calculateRootCause = (dataset: any[]) => {
  const features = Object.keys(dataset[0]).filter(k => k !== "target" && k !== "gender")
  const wrongPreds = dataset.filter(d => d.target === 0) // assume model predicts same as target for demo
  return features.map(f => {
    const values = wrongPreds.map(d => d[f])
    const corr = Math.abs(calculateCorrelation(values, wrongPreds.map(d => d.target)))
    return { feature: f, correlation: corr }
  }).sort((a, b) => b.correlation - a.correlation).slice(0, 5)
}

// Data drift: simple variance change
const calculateDataDrift = (dataset: any[]) => {
  const features = Object.keys(dataset[0]).filter(k => k !== "target" && k !== "gender")
  const variances = features.map(f => {
    const values = dataset.map(d => d[f])
    const mean = values.reduce((a, b) => a + b, 0) / values.length
    const varr = values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length
    return varr
  })
  const driftScore = 1 - Math.min(...variances) / Math.max(...variances) // simplistic drift metric
  return driftScore
}

export default function TrustScorePage() {
  const [loading, setLoading] = useState(false)
  const [featureImportance, setFeatureImportance] = useState<any[]>([])
  const [fairnessScore, setFairnessScore] = useState<number>(0)
  const [rootCause, setRootCause] = useState<any[]>([])
  const [dataDrift, setDataDrift] = useState<number>(0)
  const [trustScore, setTrustScore] = useState<number>(0)

  const runAnalysis = () => {
    setLoading(true)
    setTimeout(() => {
      const fi = calculateFeatureImportance(SAMPLE_DATASET)
      const fs = calculateFairnessScore(SAMPLE_DATASET)
      const rc = calculateRootCause(SAMPLE_DATASET)
      const dd = calculateDataDrift(SAMPLE_DATASET)
      const trust = Math.round((fi.reduce((a, b) => a + b.importance, 0)/fi.length * 0.4 + fs * 0.3 + (1-dd) * 0.3) * 100)

      setFeatureImportance(fi)
      setFairnessScore(fs)
      setRootCause(rc)
      setDataDrift(dd)
      setTrustScore(trust)
      setLoading(false)
    }, 500)
  }

  const COLORS = ['#0088FE', '#00C49F', '#FFBB28', '#FF8042', '#8884D8', '#82ca9d', '#ffc658']

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold text-slate-900">Model Trust Score</h1>
          <p className="text-slate-600 mt-1">Combined trust evaluation of your model based on explainability, fairness, root cause, and data drift</p>
        </div>
      </div>

      {loading && (
        <Alert variant="destructive">
          <Loader2 className="h-4 w-4 animate-spin mr-2" /> Calculating...
        </Alert>
      )}

      <Button onClick={runAnalysis} disabled={loading} className="mb-4">
        {loading ? <Loader2 className="w-4 h-4 animate-spin mr-2" /> : <Zap className="w-4 h-4 mr-2" />}
        Run Trust Score Analysis
      </Button>

      {trustScore > 0 && (
        <>
          <Card>
            <CardHeader>
              <CardTitle>Overall Trust Score</CardTitle>
            </CardHeader>
            <CardContent className="text-center">
              <div className="text-5xl font-bold text-blue-600">{trustScore}%</div>
              <p className="text-slate-600 mt-2">Higher score indicates higher trust in the model</p>
            </CardContent>
          </Card>

          <Tabs defaultValue="feature" className="space-y-4">
            <TabsList className="grid grid-cols-2">
              <TabsTrigger value="feature">Feature Importance</TabsTrigger>
              <TabsTrigger value="fairness">Fairness</TabsTrigger>
              <TabsTrigger value="rootcause">Root Cause</TabsTrigger>
              <TabsTrigger value="drift">Data Drift</TabsTrigger>
            </TabsList>

            <TabsContent value="feature">
              <Card>
                <CardHeader>
                  <CardTitle>Feature Importance</CardTitle>
                  <CardDescription>Correlation-based importance of features</CardDescription>
                </CardHeader>
                <CardContent className="h-80">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={featureImportance} layout="vertical" margin={{ top: 5, left: 80, bottom: 5, right: 30 }}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis type="number" />
                      <YAxis type="category" dataKey="feature" width={100}/>
                      <Tooltip formatter={(value:any)=>[value.toFixed(4),'Importance']} />
                      <Bar dataKey="importance" fill="#8884d8">
                        {featureImportance.map((entry, index)=>(
                          <Cell key={index} fill={COLORS[index % COLORS.length]} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="fairness">
              <Card>
                <CardHeader>
                  <CardTitle>Fairness Score</CardTitle>
                  <CardDescription>Based on demographic parity (gender)</CardDescription>
                </CardHeader>
                <CardContent className="text-center">
                  <div className="text-4xl font-bold text-green-600">{(fairnessScore*100).toFixed(1)}%</div>
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="rootcause">
              <Card>
                <CardHeader>
                  <CardTitle>Root Cause Analysis</CardTitle>
                  <CardDescription>Top features causing incorrect predictions</CardDescription>
                </CardHeader>
                <CardContent>
                  {rootCause.map((f,index)=>(
                    <div key={index} className="flex justify-between p-2 border rounded mb-2">
                      <span>{f.feature}</span>
                      <span>{f.correlation.toFixed(4)}</span>
                    </div>
                  ))}
                </CardContent>
              </Card>
            </TabsContent>

            <TabsContent value="drift">
              <Card>
                <CardHeader>
                  <CardTitle>Data Drift</CardTitle>
                  <CardDescription>Variance-based drift metric (simplified)</CardDescription>
                </CardHeader>
                <CardContent className="text-center">
                  <div className="text-4xl font-bold text-red-600">{(dataDrift*100).toFixed(1)}%</div>
                </CardContent>
              </Card>
            </TabsContent>
          </Tabs>
        </>
      )}
    </div>
  )
}
