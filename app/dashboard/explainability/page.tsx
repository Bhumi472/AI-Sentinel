"use client"

import { useState, useEffect, useRef } from "react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,Cell } from "recharts"

import { 
  RefreshCw,
  CheckCircle,
  AlertCircle,
  Loader2,
  Brain,
  Target,
  Zap,
  Play
} from "lucide-react"

interface FeatureImportance {
  feature: string
  importance: number
  rank: number
}

interface ShapAnalysis {
  success: boolean
  type: string
  feature_importance: FeatureImportance[]
  model_type: string
  base_value: number
  note: string
}

interface LimeAnalysis {
  success: boolean
  type: string
  instance_index: number
  explanations: Array<{
    feature: string
    weight: number
    impact: string
  }>
  prediction: number
  prediction_proba: number[] | null
  actual_value: number | null
}

// Sample dataset for demonstration
const SAMPLE_DATASET = [
  { age: 25, income: 50000, credit_score: 650, loan_amount: 10000, employed: 1, target: 0 },
  { age: 35, income: 80000, credit_score: 720, loan_amount: 15000, employed: 1, target: 1 },
  { age: 45, income: 120000, credit_score: 780, loan_amount: 20000, employed: 1, target: 1 },
  { age: 28, income: 45000, credit_score: 620, loan_amount: 8000, employed: 0, target: 0 },
  { age: 52, income: 150000, credit_score: 800, loan_amount: 25000, employed: 1, target: 1 },
  { age: 31, income: 55000, credit_score: 680, loan_amount: 12000, employed: 1, target: 0 },
  { age: 39, income: 95000, credit_score: 710, loan_amount: 18000, employed: 1, target: 1 },
  { age: 22, income: 35000, credit_score: 600, loan_amount: 5000, employed: 0, target: 0 },
  { age: 48, income: 110000, credit_score: 750, loan_amount: 22000, employed: 1, target: 1 },
  { age: 29, income: 48000, credit_score: 630, loan_amount: 9000, employed: 1, target: 0 },
]

export default function ExplainabilityPage() {
  const [activeTab, setActiveTab] = useState("feature-importance")
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState("")
  const [success, setSuccess] = useState("")
  
  const [selectedTarget, setSelectedTarget] = useState("target")
  const [instanceIndex, setInstanceIndex] = useState(0)
  
  const [shapAnalysis, setShapAnalysis] = useState<ShapAnalysis | null>(null)
  const [limeAnalysis, setLimeAnalysis] = useState<LimeAnalysis | null>(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [analysisType, setAnalysisType] = useState<"shap" | "lime" | "compare">("shap")
  const [modelTrained, setModelTrained] = useState(false)
  const [trainingProgress, setTrainingProgress] = useState(0)

  // Train a simple model and perform analysis
  const trainAndAnalyze = async () => {
    setIsAnalyzing(true)
    setError("")
    setSuccess("")

    try {
      // Step 1: Prepare data
      const features = SAMPLE_DATASET.map(row => {
        const { target, ...features } = row
        return Object.values(features)
      })
      
      const labels = SAMPLE_DATASET.map(row => row.target)
      const featureNames = Object.keys(SAMPLE_DATASET[0]).filter(name => name !== 'target')

      // Step 2: Train a simple logistic regression-like model
      setTrainingProgress(20)
      
      // Calculate coefficients using a simplified logistic regression approach
      const coefficients = await calculateLogisticRegressionCoefficients(features, labels)
      setTrainingProgress(80)

      // Step 3: Perform SHAP analysis using the coefficients
      const shapResult = await performSHAPAnalysis(features, labels, coefficients, featureNames)
      setShapAnalysis(shapResult)
      
      // Step 4: Perform LIME analysis
      const limeResult = await performLimeAnalysis(features, labels, coefficients, featureNames, instanceIndex)
      setLimeAnalysis(limeResult)

      setTrainingProgress(100)
      setSuccess("Model trained and analyzed successfully!")
      setModelTrained(true)
      setAnalysisType("shap")

    } catch (error: any) {
      console.error("Analysis error:", error)
      setError(`Analysis failed: ${error.message}`)
    } finally {
      setIsAnalyzing(false)
      setTrainingProgress(0)
    }
  }

  // Simplified logistic regression coefficient calculation
  const calculateLogisticRegressionCoefficients = async (features: number[][], labels: number[]): Promise<number[]> => {
    return new Promise((resolve) => {
      // Simple linear regression to get feature importance
      const n = features.length
      const m = features[0].length
      
      // Calculate correlations between each feature and the target
      const coefficients: number[] = []
      
      for (let j = 0; j < m; j++) {
        const featureValues = features.map(row => row[j])
        const correlation = calculateCorrelation(featureValues, labels)
        coefficients.push(Math.abs(correlation)) // Use absolute value for importance
      }
      
      // Normalize coefficients to sum to 1
      const sum = coefficients.reduce((a, b) => a + b, 0)
      const normalizedCoefficients = coefficients.map(c => c / sum)
      
      resolve(normalizedCoefficients)
    })
  }

  // Calculate Pearson correlation coefficient
  const calculateCorrelation = (x: number[], y: number[]): number => {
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

  // Perform SHAP-like analysis
  const performSHAPAnalysis = async (features: number[][], labels: number[], coefficients: number[], featureNames: string[]): Promise<ShapAnalysis> => {
    return new Promise((resolve) => {
      // Create feature importance based on coefficients
      const feature_importance: FeatureImportance[] = featureNames.map((name, index) => ({
        feature: name,
        importance: coefficients[index],
        rank: index + 1
      }))

      // Sort by importance
      feature_importance.sort((a, b) => b.importance - a.importance)
      
      // Assign ranks
      feature_importance.forEach((item, index) => {
        item.rank = index + 1
      })

      resolve({
        success: true,
        type: 'shap',
        feature_importance: feature_importance.slice(0, 10),
        model_type: 'LogisticRegression',
        base_value: labels.reduce((a, b) => a + b, 0) / labels.length,
        note: 'Feature importance calculated using correlation coefficients'
      })
    })
  }

  // Perform LIME-like analysis
  const performLimeAnalysis = async (features: number[][], labels: number[], coefficients: number[], featureNames: string[], instanceIndex: number): Promise<LimeAnalysis> => {
    return new Promise((resolve) => {
      const instance = features[instanceIndex]
      const actualValue = labels[instanceIndex]
      
      // Calculate feature contributions based on coefficients and instance values
      const explanations = featureNames.map((name, index) => {
        const weight = coefficients[index] * (instance[index] - getFeatureMean(features, index))
        return {
          feature: name,
          weight: weight,
          impact: weight >= 0 ? 'positive' : 'negative'
        }
      })

      // Sort by absolute weight
      explanations.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))

      // Calculate prediction (simplified)
      let prediction = 0
      for (let i = 0; i < featureNames.length; i++) {
        prediction += coefficients[i] * instance[i]
      }
      prediction = 1 / (1 + Math.exp(-prediction)) // Sigmoid

      resolve({
        success: true,
        type: 'lime',
        instance_index: instanceIndex,
        explanations: explanations.slice(0, 5),
        prediction: prediction,
        prediction_proba: [1 - prediction, prediction],
        actual_value: actualValue
      })
    })
  }

  // Helper function to get feature mean
  const getFeatureMean = (features: number[][], index: number): number => {
    const values = features.map(row => row[index])
    return values.reduce((a, b) => a + b, 0) / values.length
  }

  const analyzeShap = async () => {
    if (!modelTrained) {
      await trainAndAnalyze()
    }
    setAnalysisType("shap")
  }

  const analyzeLime = async () => {
    if (!modelTrained) {
      await trainAndAnalyze()
    }
    setAnalysisType("lime")
  }

  const compareExplanations = async () => {
    if (!modelTrained) {
      await trainAndAnalyze()
    }
    setAnalysisType("compare")
  }

  const getFileNameFromPath = (path: string) => {
    return path.split('/').pop() || path
  }

  const COLORS = ['#0088FE', '#00C49F', '#FFBB28', '#FF8042', '#8884D8', '#82ca9d', '#ffc658', '#8dd1e1']

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold text-slate-900">Model Explainability</h1>
          <p className="text-slate-600 mt-1">Train and analyze models directly in your browser</p>
        </div>
      </div>

      {/* Status Messages */}
      {error && (
        <Alert variant="destructive">
          <AlertCircle className="h-4 w-4" />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      {success && (
        <Alert className="border-green-200 bg-green-50">
          <CheckCircle className="h-4 w-4 text-green-600" />
          <AlertDescription className="text-green-800">{success}</AlertDescription>
        </Alert>
      )}

      {/* Configuration */}
      <Card>
        <CardHeader>
          <CardTitle>In-Browser Model Analysis</CardTitle>
          <CardDescription>Train a model and analyze it directly in your browser - no file uploads needed</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="text-sm font-medium mb-2 block">Dataset Info</label>
              <div className="p-3 border rounded bg-slate-50">
                <p className="text-sm">Sample Credit Dataset</p>
                <p className="text-xs text-slate-600">
                  {SAMPLE_DATASET.length} rows × 6 columns
                </p>
                <p className="text-xs text-slate-600 mt-1">
                  Features: age, income, credit_score, loan_amount, employed
                </p>
              </div>
            </div>

            <div>
              <label className="text-sm font-medium mb-2 block">Target Column</label>
              <select 
                className="w-full p-2 border rounded"
                value={selectedTarget}
                onChange={(e) => setSelectedTarget(e.target.value)}
              >
                <option value="target">target (loan approval)</option>
              </select>
              <p className="text-xs text-slate-500 mt-1">
                Binary classification: 0 = rejected, 1 = approved
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="text-sm font-medium mb-2 block">
                Instance Index (for LIME)
                <span className="text-xs text-slate-500 ml-1">- Row number to explain</span>
              </label>
              <input
                type="number"
                min="0"
                max={SAMPLE_DATASET.length - 1}
                value={instanceIndex}
                onChange={(e) => setInstanceIndex(parseInt(e.target.value) || 0)}
                className="w-full p-2 border rounded"
                placeholder="0"
              />
              <p className="text-xs text-slate-500 mt-1">
                Valid range: 0 to {SAMPLE_DATASET.length - 1}
              </p>
            </div>

            <div>
              <label className="text-sm font-medium mb-2 block">Training Progress</label>
              {isAnalyzing ? (
                <div className="space-y-2">
                  <div className="w-full bg-slate-200 rounded-full h-2">
                    <div 
                      className="bg-blue-600 h-2 rounded-full transition-all duration-300"
                      style={{ width: `${trainingProgress}%` }}
                    />
                  </div>
                  <p className="text-xs text-slate-600">
                    Training model... {trainingProgress}%
                  </p>
                </div>
              ) : (
                <div className="p-3 border rounded bg-slate-50">
                  <p className="text-sm">
                    {modelTrained ? '✅ Model trained' : 'Ready to train model'}
                  </p>
                </div>
              )}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <Button 
              onClick={analyzeShap} 
              disabled={isAnalyzing}
              variant={analysisType === "shap" ? "default" : "outline"}
              className="flex-1"
            >
              {isAnalyzing ? (
                <Loader2 className="w-4 h-4 animate-spin mr-2" />
              ) : (
                <Zap className="w-4 h-4 mr-2" />
              )}
              {modelTrained ? 'SHAP Analysis' : 'Train & SHAP'}
            </Button>

            <Button 
              onClick={analyzeLime} 
              disabled={isAnalyzing}
              variant={analysisType === "lime" ? "default" : "outline"}
              className="flex-1"
            >
              {isAnalyzing ? (
                <Loader2 className="w-4 h-4 animate-spin mr-2" />
              ) : (
                <Target className="w-4 h-4 mr-2" />
              )}
              {modelTrained ? 'LIME Analysis' : 'Train & LIME'}
            </Button>

            <Button 
              onClick={compareExplanations} 
              disabled={isAnalyzing}
              variant={analysisType === "compare" ? "default" : "outline"}
              className="flex-1"
            >
              {isAnalyzing ? (
                <Loader2 className="w-4 h-4 animate-spin mr-2" />
              ) : (
                <Brain className="w-4 h-4 mr-2" />
              )}
              {modelTrained ? 'Compare Both' : 'Train & Compare'}
            </Button>
          </div>

          {/* Current Instance Preview */}
          <div className="p-3 bg-slate-50 rounded-lg">
            <p className="text-xs text-slate-600">
              <strong>Current Instance #{instanceIndex}:</strong>{' '}
              {Object.entries(SAMPLE_DATASET[instanceIndex] || {}).map(([key, value]) => 
                `${key}: ${value}`
              ).join(', ')}
            </p>
          </div>
        </CardContent>
      </Card>

      {/* Main Content */}
      <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-6">
        <TabsList className="grid w-full grid-cols-2">
          <TabsTrigger value="feature-importance">Feature Importance</TabsTrigger>
          <TabsTrigger value="instance-analysis">Instance Analysis</TabsTrigger>
        </TabsList>

        {/* Feature Importance Tab */}
        <TabsContent value="feature-importance" className="space-y-6">
          {!shapAnalysis ? (
            <Card>
              <CardContent className="p-8 text-center">
                <Brain className="w-12 h-12 mx-auto mb-4 text-slate-400" />
                <h3 className="text-lg font-medium mb-2">No Model Analysis Data</h3>
                <p className="text-gray-600">Train a model and run SHAP analysis to see feature importance</p>
                <Button 
                  onClick={trainAndAnalyze} 
                  className="mt-4"
                  disabled={isAnalyzing}
                >
                  {isAnalyzing ? (
                    <Loader2 className="w-4 h-4 animate-spin mr-2" />
                  ) : (
                    <Play className="w-4 h-4 mr-2" />
                  )}
                  Train Model & Analyze
                </Button>
              </CardContent>
            </Card>
          ) : (
            <>
              {/* SHAP Feature Importance */}
              <Card>
                <CardHeader>
                  <CardTitle>SHAP Feature Importance</CardTitle>
                  <CardDescription>
                    Global feature importance based on correlation analysis
                    {shapAnalysis && (
                      <Badge variant="outline" className="ml-2">
                        Model: {shapAnalysis.model_type}
                      </Badge>
                    )}
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="h-80">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={shapAnalysis.feature_importance}
                        layout="vertical"
                        margin={{ top: 5, right: 30, left: 100, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis type="number" />
                        <YAxis 
                          type="category" 
                          dataKey="feature" 
                          width={80}
                          tick={{ fontSize: 12 }}
                        />
                        <Tooltip 
                          formatter={(value: any) => [value.toFixed(4), 'Importance']}
                        />
                        <Bar dataKey="importance" fill="#8884d8" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>

              {/* Feature Importance Details */}
              <Card>
                <CardHeader>
                  <CardTitle>Feature Importance Details</CardTitle>
                  <CardDescription>Detailed importance scores for each feature</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="space-y-4">
                    {shapAnalysis.feature_importance.map((feature, index) => (
                      <div key={feature.feature} className="flex items-center justify-between p-4 border rounded-lg">
                        <div className="flex items-center gap-4">
                          <Badge variant="outline">#{feature.rank}</Badge>
                          <div>
                            <h4 className="font-medium">{feature.feature}</h4>
                            <p className="text-sm text-slate-600">
                              Correlation-based importance
                            </p>
                          </div>
                        </div>
                        <div className="text-right">
                          <div className="text-xl font-bold text-blue-600">
                            {(feature.importance * 100).toFixed(1)}%
                          </div>
                          <div className="text-sm text-slate-500">
                            Relative Importance
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </>
          )}
        </TabsContent>

        {/* Instance Analysis Tab */}
        <TabsContent value="instance-analysis" className="space-y-6">
          {!limeAnalysis ? (
            <Card>
              <CardContent className="p-8 text-center">
                <Target className="w-12 h-12 mx-auto mb-4 text-slate-400" />
                <h3 className="text-lg font-medium mb-2">No Instance Analysis Data</h3>
                <p className="text-gray-600">Train a model and run LIME analysis to see instance-level explanations</p>
                <Button 
                  onClick={trainAndAnalyze} 
                  className="mt-4"
                  disabled={isAnalyzing}
                >
                  {isAnalyzing ? (
                    <Loader2 className="w-4 h-4 animate-spin mr-2" />
                  ) : (
                    <Play className="w-4 h-4 mr-2" />
                  )}
                  Train Model & Analyze
                </Button>
              </CardContent>
            </Card>
          ) : (
            <>
              {/* LIME Instance Explanation */}
              <Card>
                <CardHeader>
                  <CardTitle>LIME Instance Explanation</CardTitle>
                  <CardDescription>
                    Local interpretable explanations for instance #{limeAnalysis.instance_index}
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  {/* Prediction Summary */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
                    <div className="text-center p-4 border rounded-lg bg-blue-50">
                      <p className="text-sm text-slate-600">Prediction</p>
                      <p className="text-2xl font-bold text-blue-600">
                        {(limeAnalysis.prediction * 100).toFixed(1)}%
                      </p>
                      <p className="text-xs text-slate-600">
                        Probability of approval
                      </p>
                    </div>
                    <div className="text-center p-4 border rounded-lg bg-green-50">
                      <p className="text-sm text-slate-600">Actual Value</p>
                      <p className="text-2xl font-bold text-green-600">
                        {limeAnalysis.actual_value === 1 ? 'Approved' : 'Rejected'}
                      </p>
                      <p className="text-xs text-slate-600">
                        Ground truth
                      </p>
                    </div>
                    <div className="text-center p-4 border rounded-lg bg-purple-50">
                      <p className="text-sm text-slate-600">Instance Index</p>
                      <p className="text-2xl font-bold text-purple-600">
                        #{limeAnalysis.instance_index}
                      </p>
                      <p className="text-xs text-slate-600">
                        Data point analyzed
                      </p>
                    </div>
                  </div>

                  {/* Feature Contributions */}
                  <div className="h-80 mb-6">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={limeAnalysis.explanations}
                        layout="vertical"
                        margin={{ top: 5, right: 30, left: 100, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis type="number" />
                        <YAxis 
                          type="category" 
                          dataKey="feature" 
                          width={80}
                          tick={{ fontSize: 12 }}
                        />
                        <Tooltip 
                          formatter={(value: any) => [value.toFixed(4), 'Weight']}
                        />
                        <Bar dataKey="weight" fill="#8884d8">
                          {limeAnalysis.explanations.map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.impact === 'positive' ? '#00C49F' : '#FF8042'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  {/* Feature Impact Details */}
                  <div className="space-y-3">
                    <h4 className="font-medium text-lg">Feature Impact Details</h4>
                    {limeAnalysis.explanations.map((explanation, index) => (
                      <div key={index} className="flex items-center justify-between p-3 border rounded-lg">
                        <div className="flex items-center gap-3">
                          <div className={`w-3 h-3 rounded-full ${
                            explanation.impact === 'positive' ? 'bg-green-500' : 'bg-red-500'
                          }`} />
                          <span className="font-medium">{explanation.feature}</span>
                        </div>
                        <div className="text-right">
                          <div className={`text-lg font-bold ${
                            explanation.impact === 'positive' ? 'text-green-600' : 'text-red-600'
                          }`}>
                            {explanation.weight > 0 ? '+' : ''}{explanation.weight.toFixed(4)}
                          </div>
                          <div className="text-sm text-slate-500 capitalize">
                            {explanation.impact} impact
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </>
          )}
        </TabsContent>
      </Tabs>
    </div>
  )
}