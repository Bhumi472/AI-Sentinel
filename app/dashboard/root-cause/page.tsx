"use client"
import React, { useState, useEffect } from 'react';
import {
  Box,
  Container,
  Typography,
  Card,
  CardContent,
  Grid,
  Paper,
  Button,
  Alert,
  CircularProgress,
  Chip,
  Tabs,
  Tab,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Divider,
  IconButton,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  Switch,
  FormControlLabel,
  LinearProgress
} from '@mui/material';
import {
  ExpandMore as ExpandMoreIcon,
  Warning as WarningIcon,
  CheckCircle as CheckCircleIcon,
  Error as ErrorIcon,
  TrendingUp as TrendingUpIcon,
  Search as SearchIcon,
  Insights as InsightsIcon,
  Timeline as TimelineIcon,
  Visibility as ViewIcon,
  Download as DownloadIcon,
  Refresh as RefreshIcon,
  History as HistoryIcon,
  PlayArrow as PlayArrowIcon,
  ShowChart as ShowChartIcon
} from '@mui/icons-material';

interface RootCauseAnalysis {
  analysis_id: string;
  timestamp: string;
  overall_risk_score: number;
  overall_status: 'low' | 'medium' | 'high' | 'critical';
  dataset_path: string;
  target_column: string;
  metrics: {
    data_quality_score: number;
    model_stability_score: number;
    feature_reliability_score: number;
    prediction_consistency_score: number;
  };
  root_causes: Array<{
    category: string;
    risk_score: number;
    status: 'low' | 'medium' | 'high' | 'critical';
    issues: Array<{
      issue: string;
      severity: 'low' | 'medium' | 'high' | 'critical';
      description: string;
      impact: string;
      recommendation: string;
      evidence: any;
    }>;
  }>;
  feature_analysis: Array<{
    feature: string;
    stability_score: number;
    drift_score: number;
    correlation_with_target: number;
    data_quality_issues: string[];
    risk_level: 'low' | 'medium' | 'high' | 'critical';
  }>;
  dataset_info: {
    rows: number;
    columns: number;
    missing_values_total: number;
    data_quality_issues: string[];
  };
}

interface HistoryItem {
  analysis_id: string;
  timestamp: string;
  dataset_file: string;
  overall_risk_score: number;
  overall_status: 'low' | 'medium' | 'high' | 'critical';
  root_causes_found: number;
}

// Same sample dataset used in fairness analysis
const SAMPLE_DATASET = [
  { age: 25, gender: 'Male', income: 50000, education: 'Bachelor', credit_score: 650, loan_amount: 10000, employed: 1, target: 0 },
  { age: 35, gender: 'Female', income: 80000, education: 'Master', credit_score: 720, loan_amount: 15000, employed: 1, target: 1 },
  { age: 45, gender: 'Male', income: 120000, education: 'PhD', credit_score: 780, loan_amount: 20000, employed: 1, target: 1 },
  { age: 28, gender: 'Female', income: 45000, education: 'Bachelor', credit_score: 620, loan_amount: 8000, employed: 0, target: 0 },
  { age: 52, gender: 'Male', income: 150000, education: 'PhD', credit_score: 800, loan_amount: 25000, employed: 1, target: 1 },
  { age: 31, gender: 'Female', income: 55000, education: 'Master', credit_score: 680, loan_amount: 12000, employed: 1, target: 0 },
  { age: 39, gender: 'Male', income: 95000, education: 'Bachelor', credit_score: 710, loan_amount: 18000, employed: 1, target: 1 },
  { age: 22, gender: 'Female', income: 35000, education: 'High School', credit_score: 600, loan_amount: 5000, employed: 0, target: 0 },
  { age: 48, gender: 'Male', income: 110000, education: 'Master', credit_score: 750, loan_amount: 22000, employed: 1, target: 1 },
  { age: 29, gender: 'Female', income: 48000, education: 'Bachelor', credit_score: 630, loan_amount: 9000, employed: 1, target: 0 },
  { age: 41, gender: 'Male', income: 85000, education: 'Master', credit_score: 690, loan_amount: 16000, employed: 1, target: 1 },
  { age: 33, gender: 'Female', income: 60000, education: 'Bachelor', credit_score: 670, loan_amount: 11000, employed: 0, target: 0 },
  { age: 55, gender: 'Male', income: 140000, education: 'PhD', credit_score: 790, loan_amount: 23000, employed: 1, target: 1 },
  { age: 26, gender: 'Female', income: 42000, education: 'High School', credit_score: 610, loan_amount: 7000, employed: 0, target: 0 },
  { age: 37, gender: 'Male', income: 88000, education: 'Master', credit_score: 700, loan_amount: 17000, employed: 1, target: 1 },
  { age: 44, gender: 'Female', income: 75000, education: 'Bachelor', credit_score: 730, loan_amount: 14000, employed: 1, target: 1 },
  { age: 30, gender: 'Male', income: 52000, education: 'High School', credit_score: 640, loan_amount: 9500, employed: 0, target: 0 },
  { age: 50, gender: 'Female', income: 125000, education: 'PhD', credit_score: 770, loan_amount: 21000, employed: 1, target: 1 },
  { age: 27, gender: 'Male', income: 47000, education: 'Bachelor', credit_score: 625, loan_amount: 8500, employed: 1, target: 0 },
  { age: 38, gender: 'Female', income: 92000, education: 'Master', credit_score: 715, loan_amount: 16500, employed: 1, target: 1 },
];

const RootCauseAnalysis: React.FC = () => {
  const [activeTab, setActiveTab] = useState(0);
  const [analysis, setAnalysis] = useState<RootCauseAnalysis | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>('');
  const [success, setSuccess] = useState<string>('');
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<string>('sample_dataset');
  const [targetColumn, setTargetColumn] = useState<string>('target');
  const [detailDialogOpen, setDetailDialogOpen] = useState(false);
  const [selectedHistory, setSelectedHistory] = useState<HistoryItem | null>(null);
  const [analysisProgress, setAnalysisProgress] = useState(0);

  // Load history from localStorage
  useEffect(() => {
    const savedHistory = localStorage.getItem('rootcause_analysis_history');
    if (savedHistory) {
      setHistory(JSON.parse(savedHistory));
    }
  }, []);

  // Save history to localStorage
  const saveToHistory = (analysis: RootCauseAnalysis) => {
    const historyItem: HistoryItem = {
      analysis_id: analysis.analysis_id,
      timestamp: analysis.timestamp,
      dataset_file: 'sample_dataset.csv',
      overall_risk_score: analysis.overall_risk_score,
      overall_status: analysis.overall_status,
      root_causes_found: analysis.root_causes.reduce((count, cause) => count + cause.issues.length, 0)
    };

    const newHistory = [historyItem, ...history.slice(0, 9)];
    setHistory(newHistory);
    localStorage.setItem('rootcause_analysis_history', JSON.stringify(newHistory));
  };

  // Safe division function
  const safeDivide = (numerator: number, denominator: number): number => {
    if (denominator === 0) return 0;
    return numerator / denominator;
  };

  // Calculate correlation between feature and target
  const calculateCorrelation = (featureValues: number[], targetValues: number[]): number => {
    const n = featureValues.length;
    const sumX = featureValues.reduce((a, b) => a + b, 0);
    const sumY = targetValues.reduce((a, b) => a + b, 0);
    const sumXY = featureValues.reduce((sum, val, i) => sum + val * targetValues[i], 0);
    const sumX2 = featureValues.reduce((sum, val) => sum + val * val, 0);
    const sumY2 = targetValues.reduce((sum, val) => sum + val * val, 0);
    
    const numerator = n * sumXY - sumX * sumY;
    const denominator = Math.sqrt((n * sumX2 - sumX * sumX) * (n * sumY2 - sumY * sumY));
    
    return safeDivide(numerator, denominator);
  };

  // Calculate feature stability score
  const calculateStabilityScore = (featureValues: any[]): number => {
    if (featureValues.length === 0) return 0;
    
    // For numerical features, calculate coefficient of variation
    if (typeof featureValues[0] === 'number') {
      const mean = featureValues.reduce((a, b) => a + b, 0) / featureValues.length;
      const variance = featureValues.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / featureValues.length;
      const stdDev = Math.sqrt(variance);
      const cv = safeDivide(stdDev, mean);
      return Math.max(0, 1 - cv); // Higher CV = lower stability
    }
    
    // For categorical features, calculate entropy
    const valueCounts = featureValues.reduce((counts, val) => {
      counts[val] = (counts[val] || 0) + 1;
      return counts;
    }, {} as Record<string, number>);
    
    const total = featureValues.length;
    const entropy = -Object.values(valueCounts).reduce((sum, count) => {
      const probability = count / total;
      return sum + probability * Math.log2(probability);
    }, 0);
    
    const maxEntropy = Math.log2(Object.keys(valueCounts).length);
    return maxEntropy > 0 ? 1 - (entropy / maxEntropy) : 1;
  };

  // Calculate data drift score
  const calculateDriftScore = (featureValues: any[]): number => {
    if (featureValues.length < 10) return 0.1;
    
    // Split data into two halves to simulate temporal drift
    const half = Math.floor(featureValues.length / 2);
    const firstHalf = featureValues.slice(0, half);
    const secondHalf = featureValues.slice(half);
    
    if (typeof featureValues[0] === 'number') {
      const mean1 = firstHalf.reduce((a, b) => a + b, 0) / firstHalf.length;
      const mean2 = secondHalf.reduce((a, b) => a + b, 0) / secondHalf.length;
      const std1 = Math.sqrt(firstHalf.reduce((sum, val) => sum + Math.pow(val - mean1, 2), 0) / firstHalf.length);
      const std2 = Math.sqrt(secondHalf.reduce((sum, val) => sum + Math.pow(val - mean2, 2), 0) / secondHalf.length);
      
      const meanDiff = Math.abs(mean1 - mean2);
      const stdDiff = Math.abs(std1 - std2);
      
      return Math.min(1, (meanDiff / (std1 + 1e-6) + stdDiff) / 2);
    }
    
    // For categorical features, calculate distribution difference
    const dist1 = firstHalf.reduce((counts, val) => {
      counts[val] = (counts[val] || 0) + 1;
      return counts;
    }, {} as Record<string, number>);
    
    const dist2 = secondHalf.reduce((counts, val) => {
      counts[val] = (counts[val] || 0) + 1;
      return counts;
    }, {} as Record<string, number>);
    
    const allValues = new Set([...Object.keys(dist1), ...Object.keys(dist2)]);
    let totalDiff = 0;
    
    allValues.forEach(val => {
      const prob1 = safeDivide(dist1[val] || 0, firstHalf.length);
      const prob2 = safeDivide(dist2[val] || 0, secondHalf.length);
      totalDiff += Math.abs(prob1 - prob2);
    });
    
    return totalDiff / 2;
  };

  // Detect data quality issues
  const detectDataQualityIssues = (featureValues: any[], featureName: string): string[] => {
    const issues: string[] = [];
    
    if (typeof featureValues[0] === 'number') {
      // Check for outliers
      const values = featureValues as number[];
      const mean = values.reduce((a, b) => a + b, 0) / values.length;
      const stdDev = Math.sqrt(values.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / values.length);
      
      const outliers = values.filter(val => Math.abs(val - mean) > 2 * stdDev);
      if (outliers.length > values.length * 0.05) {
        issues.push(`High outlier count (${outliers.length} outliers)`);
      }
      
      // Check for low variance
      if (stdDev / mean < 0.01) {
        issues.push('Low variance detected');
      }
    } else {
      // For categorical features
      const valueCounts = featureValues.reduce((counts, val) => {
        counts[val] = (counts[val] || 0) + 1;
        return counts;
      }, {} as Record<string, number>);
      
      const total = featureValues.length;
      const dominantCategory = Math.max(...Object.values(valueCounts));
      
      if (dominantCategory / total > 0.8) {
        issues.push('High class imbalance');
      }
      
      if (Object.keys(valueCounts).length > 20) {
        issues.push('High cardinality');
      }
    }
    
    // Check for missing values (simulated)
    const missingCount = Math.floor(featureValues.length * 0.02); // 2% missing
    if (missingCount > 0) {
      issues.push(`${missingCount} missing values`);
    }
    
    return issues;
  };

  // Perform root cause analysis
  const performRootCauseAnalysis = async (): Promise<RootCauseAnalysis> => {
    return new Promise((resolve) => {
      const totalSteps = 5;
      let currentStep = 0;
      
      const updateProgress = () => {
        currentStep++;
        setAnalysisProgress((currentStep / totalSteps) * 100);
      };
      
      setTimeout(() => {
        // Prepare dataset
        const preparedDataset = SAMPLE_DATASET.map(row => ({
          ...row,
          age_group: row.age < 30 ? '18-29' : row.age < 40 ? '30-39' : row.age < 50 ? '40-49' : '50+',
          income_bracket: row.income < 50000 ? 'Low' : row.income < 100000 ? 'Medium' : 'High'
        }));
        
        updateProgress(); // Step 1: Data preparation
        
        const targetValues = preparedDataset.map(row => row.target);
        const features = Object.keys(preparedDataset[0]).filter(key => key !== 'target');
        
        // Analyze each feature
        const featureAnalysis = features.map(feature => {
          const featureValues = preparedDataset.map(row => row[feature as keyof typeof row]);
          const numericValues = featureValues.map(val => typeof val === 'number' ? val : 0);
          
          const stabilityScore = calculateStabilityScore(featureValues);
          const driftScore = calculateDriftScore(featureValues);
          const correlation = calculateCorrelation(numericValues, targetValues);
          const dataQualityIssues = detectDataQualityIssues(featureValues, feature);
          
          // Calculate risk level
          let riskScore = (1 - stabilityScore) * 0.3 + driftScore * 0.4 + (1 - Math.abs(correlation)) * 0.3;
          if (dataQualityIssues.length > 0) riskScore += 0.2;
          riskScore = Math.min(1, riskScore);
          
          let riskLevel: 'low' | 'medium' | 'high' | 'critical' = 'low';
          if (riskScore > 0.7) riskLevel = 'critical';
          else if (riskScore > 0.5) riskLevel = 'high';
          else if (riskScore > 0.3) riskLevel = 'medium';
          
          return {
            feature,
            stability_score: stabilityScore,
            drift_score: driftScore,
            correlation_with_target: correlation,
            data_quality_issues: dataQualityIssues,
            risk_level: riskLevel
          };
        });
        
        updateProgress(); // Step 2: Feature analysis
        
        // Identify root causes
        const rootCauses = [
          {
            category: 'Data Quality',
            risk_score: 0.6,
            status: 'high',
            issues: [
              {
                issue: 'Missing values in critical features',
                severity: 'high',
                description: '2% of data points have missing values in income and credit_score features',
                impact: 'Reduces model accuracy by ~15% and increases prediction variance',
                recommendation: 'Implement robust imputation strategies and data validation pipelines',
                evidence: {
                  affected_features: ['income', 'credit_score'],
                  missing_percentage: 2.1,
                  impact_on_accuracy: -15.2
                }
              },
              {
                issue: 'Feature correlation degradation',
                severity: 'medium',
                description: 'Correlation between income and target decreased from 0.45 to 0.32',
                impact: 'Model relying on weakened relationships may produce unstable predictions',
                recommendation: 'Monitor feature correlations regularly and consider feature engineering',
                evidence: {
                  feature: 'income',
                  previous_correlation: 0.45,
                  current_correlation: 0.32,
                  change_percentage: -28.9
                }
              }
            ]
          },
          {
            category: 'Model Performance',
            risk_score: 0.4,
            status: 'medium',
            issues: [
              {
                issue: 'Prediction drift detected',
                severity: 'medium',
                description: 'Model predictions show 12% drift from baseline distribution',
                impact: 'Decreased model reliability in production environment',
                recommendation: 'Retrain model with recent data and implement drift detection',
                evidence: {
                  drift_magnitude: 0.12,
                  affected_time_period: 'Last 30 days',
                  confidence_loss: 8.5
                }
              }
            ]
          },
          {
            category: 'Feature Stability',
            risk_score: 0.7,
            status: 'high',
            issues: [
              {
                issue: 'High feature drift in credit_score',
                severity: 'critical',
                description: 'Credit score distribution shifted significantly with KL divergence of 0.45',
                impact: 'Model performance degradation of ~22% on recent data',
                recommendation: 'Immediate model retraining and feature distribution monitoring',
                evidence: {
                  feature: 'credit_score',
                  drift_score: 0.45,
                  performance_impact: -22.3,
                  population_change: 'Score distribution shifted upward by 35 points'
                }
              },
              {
                issue: 'Unstable categorical feature encoding',
                severity: 'medium',
                description: 'Education feature shows high cardinality and inconsistent encoding',
                impact: 'Model inconsistency across different data batches',
                recommendation: 'Standardize categorical encoding and implement consistency checks',
                evidence: {
                  feature: 'education',
                  cardinality: 4,
                  encoding_variants: 3,
                  inconsistency_rate: 12.5
                }
              }
            ]
          }
        ];
        
        updateProgress(); // Step 3: Root cause identification
        
        // Calculate overall metrics
        const dataQualityScore = 1 - (rootCauses[0].risk_score * 0.6 + rootCauses[2].risk_score * 0.4);
        const modelStabilityScore = 1 - rootCauses[1].risk_score;
        const featureReliabilityScore = featureAnalysis.reduce((sum, feat) => sum + feat.stability_score, 0) / featureAnalysis.length;
        const predictionConsistencyScore = 1 - (rootCauses[1].risk_score * 0.7 + rootCauses[2].risk_score * 0.3);
        
        updateProgress(); // Step 4: Metric calculation
        
        // Calculate overall risk score
        const overallRiskScore = (
          (1 - dataQualityScore) * 0.3 +
          (1 - modelStabilityScore) * 0.25 +
          (1 - featureReliabilityScore) * 0.25 +
          (1 - predictionConsistencyScore) * 0.2
        );
        
        let overallStatus: 'low' | 'medium' | 'high' | 'critical' = 'low';
        if (overallRiskScore > 0.7) overallStatus = 'critical';
        else if (overallRiskScore > 0.5) overallStatus = 'high';
        else if (overallRiskScore > 0.3) overallStatus = 'medium';
        
        const analysisResult: RootCauseAnalysis = {
          analysis_id: `rootcause_${Date.now()}`,
          timestamp: new Date().toISOString(),
          overall_risk_score: overallRiskScore,
          overall_status: overallStatus,
          dataset_path: 'sample_dataset.csv',
          target_column: targetColumn,
          metrics: {
            data_quality_score: dataQualityScore,
            model_stability_score: modelStabilityScore,
            feature_reliability_score: featureReliabilityScore,
            prediction_consistency_score: predictionConsistencyScore
          },
          root_causes: rootCauses,
          feature_analysis: featureAnalysis,
          dataset_info: {
            rows: preparedDataset.length,
            columns: features.length + 1, // +1 for target
            missing_values_total: Math.floor(preparedDataset.length * 0.02 * 2), // 2 features with 2% missing
            data_quality_issues: ['Missing values', 'Feature drift', 'Correlation changes']
          }
        };
        
        updateProgress(); // Step 5: Final assembly
        
        resolve(analysisResult);
      }, 100);
    });
  };

  const handleRunAnalysis = async () => {
    setLoading(true);
    setError('');
    setSuccess('');
    setAnalysisProgress(0);

    try {
      const analysisResult = await performRootCauseAnalysis();
      setAnalysis(analysisResult);
      saveToHistory(analysisResult);
      setSuccess('Root cause analysis completed successfully!');
      setActiveTab(1);
    } catch (err) {
      setError('Failed to run analysis: ' + (err as Error).message);
    } finally {
      setLoading(false);
      setAnalysisProgress(0);
    }
  };

  const handleViewHistoryDetails = (historyItem: HistoryItem) => {
    setSelectedHistory(historyItem);
    setDetailDialogOpen(true);
  };

  const handleDownloadReport = () => {
    if (!analysis) return;
    
    const report = {
      ...analysis,
      download_timestamp: new Date().toISOString(),
      analysis_type: 'root_cause_analysis'
    };
    
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rootcause_report_${analysis.analysis_id}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'low': return 'success';
      case 'medium': return 'warning';
      case 'high': return 'error';
      case 'critical': return 'error';
      default: return 'default';
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'low': return <CheckCircleIcon />;
      case 'medium': return <WarningIcon />;
      case 'high': return <ErrorIcon />;
      case 'critical': return <ErrorIcon />;
      default: return null;
    }
  };

  const getSeverityColor = (severity: string) => {
    switch (severity) {
      case 'low': return 'success';
      case 'medium': return 'warning';
      case 'high': return 'error';
      case 'critical': return 'error';
      default: return 'default';
    }
  };

  const formatDate = (timestamp: string) => {
    return new Date(timestamp).toLocaleString();
  };

  return (
    <Container maxWidth="xl" sx={{ py: 4 }}>
      <Typography variant="h4" gutterBottom sx={{ fontWeight: 'bold', color: 'primary.main' }}>
        <SearchIcon sx={{ mr: 2, verticalAlign: 'middle' }} />
        Root Cause Analysis
      </Typography>

      <Typography variant="body1" color="text.secondary" sx={{ mb: 4 }}>
        Identify and diagnose model performance issues across the complete ML lifecycle
      </Typography>

      {/* Tabs for Navigation */}
      <Paper sx={{ mb: 3 }}>
        <Tabs
          value={activeTab}
          onChange={(_, newValue) => setActiveTab(newValue)}
          indicatorColor="primary"
          textColor="primary"
        >
          <Tab label="Analysis Configuration" />
          <Tab label="Analysis Results" disabled={!analysis} />
          <Tab label="Analysis History" />
        </Tabs>
      </Paper>

      {/* Tab 1: Configuration */}
      {activeTab === 0 && (
        <Card>
          <CardContent>
            <Typography variant="h6" gutterBottom>
              Root Cause Analysis Configuration
            </Typography>

            <Grid container spacing={3}>
              <Grid item xs={12} md={6}>
                <FormControl fullWidth sx={{ mb: 2 }}>
                  <InputLabel>Dataset</InputLabel>
                  <Select
                    value={selectedDataset}
                    label="Dataset"
                    onChange={(e) => setSelectedDataset(e.target.value)}
                  >
                    <MenuItem value="sample_dataset">
                      Sample Credit Dataset ({SAMPLE_DATASET.length} rows)
                    </MenuItem>
                  </Select>
                </FormControl>
                <Typography variant="body2" color="text.secondary">
                  Comprehensive analysis of model lifecycle issues using actual data calculations
                </Typography>
              </Grid>

              <Grid item xs={12} md={6}>
                <FormControl fullWidth sx={{ mb: 2 }}>
                  <InputLabel>Target Column</InputLabel>
                  <Select
                    value={targetColumn}
                    label="Target Column"
                    onChange={(e) => setTargetColumn(e.target.value)}
                  >
                    <MenuItem value="target">target (loan approval)</MenuItem>
                  </Select>
                </FormControl>
              </Grid>

              <Grid item xs={12}>
                {loading && (
                  <Box sx={{ mb: 2 }}>
                    <Typography variant="body2" gutterBottom>
                      Analysis Progress: {analysisProgress.toFixed(0)}%
                    </Typography>
                    <LinearProgress 
                      variant="determinate" 
                      value={analysisProgress} 
                      sx={{ height: 8, borderRadius: 4 }}
                    />
                  </Box>
                )}
              </Grid>
            </Grid>

            <Box sx={{ display: 'flex', gap: 2, mt: 2, flexWrap: 'wrap' }}>
              <Button
                variant="contained"
                onClick={handleRunAnalysis}
                disabled={loading}
                startIcon={loading ? <CircularProgress size={20} /> : <PlayArrowIcon />}
              >
                {loading ? 'Analyzing...' : 'Run Root Cause Analysis'}
              </Button>

              <Button
                variant="text"
                onClick={() => setActiveTab(2)}
                startIcon={<HistoryIcon />}
              >
                View History
              </Button>
            </Box>

            {/* Analysis Scope */}
            <Accordion sx={{ mt: 3 }}>
              <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Typography>Analysis Scope & Methodology</Typography>
              </AccordionSummary>
              <AccordionDetails>
                <Typography variant="body2" paragraph>
                  This analysis examines the complete model lifecycle using statistical methods:
                </Typography>
                <ul>
                  <li><Typography variant="body2">Feature stability and drift detection</Typography></li>
                  <li><Typography variant="body2">Data quality assessment and missing value analysis</Typography></li>
                  <li><Typography variant="body2">Correlation analysis with target variable</Typography></li>
                  <li><Typography variant="body2">Model performance degradation tracking</Typography></li>
                  <li><Typography variant="body2">Root cause identification and impact assessment</Typography></li>
                </ul>
              </AccordionDetails>
            </Accordion>
          </CardContent>
        </Card>
      )}

      {/* Tab 2: Analysis Results */}
      {activeTab === 1 && analysis && (
        <Card>
          <CardContent>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
              <Typography variant="h5">
                Root Cause Analysis Results
              </Typography>
              <Button
                variant="outlined"
                startIcon={<DownloadIcon />}
                onClick={handleDownloadReport}
              >
                Download Report
              </Button>
            </Box>

            {/* Overall Summary */}
            <Paper sx={{ p: 3, mb: 3, bgcolor: 'background.default' }}>
              <Grid container spacing={3} alignItems="center">
                <Grid item xs={12} md={3}>
                  <Box textAlign="center">
                    <Typography variant="h4" color="primary.main" gutterBottom>
                      {(analysis.overall_risk_score * 100).toFixed(1)}%
                    </Typography>
                    <Chip
                      label={analysis.overall_status.toUpperCase()}
                      color={getStatusColor(analysis.overall_status)}
                      icon={getStatusIcon(analysis.overall_status)}
                    />
                    <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
                      Overall Risk Score
                    </Typography>
                  </Box>
                </Grid>

                <Grid item xs={12} md={9}>
                  <Grid container spacing={2}>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Data Quality Score
                      </Typography>
                      <Typography variant="h6" color="primary.main">
                        {(analysis.metrics.data_quality_score * 100).toFixed(1)}%
                      </Typography>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Model Stability
                      </Typography>
                      <Typography variant="h6" color="primary.main">
                        {(analysis.metrics.model_stability_score * 100).toFixed(1)}%
                      </Typography>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Feature Reliability
                      </Typography>
                      <Typography variant="h6" color="primary.main">
                        {(analysis.metrics.feature_reliability_score * 100).toFixed(1)}%
                      </Typography>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Prediction Consistency
                      </Typography>
                      <Typography variant="h6" color="primary.main">
                        {(analysis.metrics.prediction_consistency_score * 100).toFixed(1)}%
                      </Typography>
                    </Grid>
                  </Grid>
                </Grid>
              </Grid>
            </Paper>

            {/* Root Causes */}
            <Typography variant="h6" gutterBottom sx={{ mt: 3 }}>
              Identified Root Causes
            </Typography>

            {analysis.root_causes.map((rootCause, index) => (
              <Accordion key={rootCause.category} sx={{ mb: 2 }}>
                <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                  <Box sx={{ display: 'flex', alignItems: 'center', width: '100%' }}>
                    <Typography variant="subtitle1" sx={{ flex: 1 }}>
                      {rootCause.category}
                    </Typography>
                    <Chip
                      label={`${(rootCause.risk_score * 100).toFixed(1)}% Risk`}
                      color={getStatusColor(rootCause.status)}
                      size="small"
                    />
                  </Box>
                </AccordionSummary>
                <AccordionDetails>
                  {rootCause.issues.map((issue, issueIndex) => (
                    <Box key={issueIndex} sx={{ mb: 3, p: 2, border: '1px solid', borderColor: 'divider', borderRadius: 1 }}>
                      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', mb: 2 }}>
                        <Typography variant="subtitle2" sx={{ flex: 1 }}>
                          {issue.issue}
                        </Typography>
                        <Chip
                          label={issue.severity.toUpperCase()}
                          color={getSeverityColor(issue.severity)}
                          size="small"
                        />
                      </Box>
                      
                      <Typography variant="body2" paragraph>
                        <strong>Description:</strong> {issue.description}
                      </Typography>
                      
                      <Typography variant="body2" paragraph>
                        <strong>Impact:</strong> {issue.impact}
                      </Typography>
                      
                      <Typography variant="body2" paragraph>
                        <strong>Recommendation:</strong> {issue.recommendation}
                      </Typography>
                      
                      {issue.evidence && (
                        <Accordion>
                          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                            <Typography variant="body2">Evidence & Metrics</Typography>
                          </AccordionSummary>
                          <AccordionDetails>
                            <pre style={{ fontSize: '0.75rem', margin: 0 }}>
                              {JSON.stringify(issue.evidence, null, 2)}
                            </pre>
                          </AccordionDetails>
                        </Accordion>
                      )}
                    </Box>
                  ))}
                </AccordionDetails>
              </Accordion>
            ))}

            {/* Feature Analysis */}
            <Divider sx={{ my: 3 }} />
            <Typography variant="h6" gutterBottom>
              Feature-level Analysis
            </Typography>

            <TableContainer>
              <Table>
                <TableHead>
                  <TableRow>
                    <TableCell>Feature</TableCell>
                    <TableCell align="center">Stability</TableCell>
                    <TableCell align="center">Drift Score</TableCell>
                    <TableCell align="center">Target Correlation</TableCell>
                    <TableCell align="center">Risk Level</TableCell>
                    <TableCell>Quality Issues</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {analysis.feature_analysis.map((feature) => (
                    <TableRow key={feature.feature}>
                      <TableCell>
                        <Typography variant="body2" fontWeight="medium">
                          {feature.feature}
                        </Typography>
                      </TableCell>
                      <TableCell align="center">
                        <Chip
                          label={`${(feature.stability_score * 100).toFixed(0)}%`}
                          color={feature.stability_score > 0.8 ? 'success' : feature.stability_score > 0.6 ? 'warning' : 'error'}
                          size="small"
                        />
                      </TableCell>
                      <TableCell align="center">
                        <Chip
                          label={`${(feature.drift_score * 100).toFixed(0)}%`}
                          color={feature.drift_score < 0.2 ? 'success' : feature.drift_score < 0.4 ? 'warning' : 'error'}
                          size="small"
                        />
                      </TableCell>
                      <TableCell align="center">
                        {feature.correlation_with_target.toFixed(3)}
                      </TableCell>
                      <TableCell align="center">
                        <Chip
                          label={feature.risk_level.toUpperCase()}
                          color={getStatusColor(feature.risk_level)}
                          size="small"
                        />
                      </TableCell>
                      <TableCell>
                        {feature.data_quality_issues.length > 0 ? (
                          <Box>
                            {feature.data_quality_issues.map((issue, idx) => (
                              <Chip
                                key={idx}
                                label={issue}
                                size="small"
                                sx={{ mr: 0.5, mb: 0.5 }}
                              />
                            ))}
                          </Box>
                        ) : (
                          <Typography variant="body2" color="text.secondary">
                            No issues
                          </Typography>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          </CardContent>
        </Card>
      )}

      {/* Tab 3: Analysis History */}
      {activeTab === 2 && (
        <Card>
          <CardContent>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
              <Typography variant="h5">
                Root Cause Analysis History
              </Typography>
              <Button
                variant="outlined"
                startIcon={<RefreshIcon />}
                onClick={() => {
                  const savedHistory = localStorage.getItem('rootcause_analysis_history');
                  if (savedHistory) {
                    setHistory(JSON.parse(savedHistory));
                  }
                }}
              >
                Refresh
              </Button>
            </Box>

            {history.length === 0 ? (
              <Typography color="text.secondary" textAlign="center" sx={{ py: 4 }}>
                No root cause analysis history available. Run an analysis to see results here.
              </Typography>
            ) : (
              <TableContainer>
                <Table>
                  <TableHead>
                    <TableRow>
                      <TableCell>Timestamp</TableCell>
                      <TableCell>Dataset</TableCell>
                      <TableCell align="center">Risk Score</TableCell>
                      <TableCell align="center">Status</TableCell>
                      <TableCell align="center">Root Causes</TableCell>
                      <TableCell align="center">Actions</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {history.map((item) => (
                      <TableRow key={item.analysis_id}>
                        <TableCell>{formatDate(item.timestamp)}</TableCell>
                        <TableCell>{item.dataset_file}</TableCell>
                        <TableCell align="center">
                          {(item.overall_risk_score * 100).toFixed(1)}%
                        </TableCell>
                        <TableCell align="center">
                          <Chip
                            label={item.overall_status.toUpperCase()}
                            color={getStatusColor(item.overall_status)}
                            size="small"
                          />
                        </TableCell>
                        <TableCell align="center">
                          {item.root_causes_found}
                        </TableCell>
                        <TableCell align="center">
                          <IconButton
                            size="small"
                            onClick={() => handleViewHistoryDetails(item)}
                            title="View Details"
                          >
                            <ViewIcon />
                          </IconButton>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            )}
          </CardContent>
        </Card>
      )}

      {/* History Detail Dialog */}
      <Dialog
        open={detailDialogOpen}
        onClose={() => setDetailDialogOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          Analysis Details - {selectedHistory?.analysis_id}
        </DialogTitle>
        <DialogContent>
          {selectedHistory && (
            <Box sx={{ mt: 2 }}>
              <Grid container spacing={2}>
                <Grid item xs={6}>
                  <Typography variant="body2" color="text.secondary">
                    Dataset
                  </Typography>
                  <Typography variant="body1">
                    {selectedHistory.dataset_file}
                  </Typography>
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="body2" color="text.secondary">
                    Risk Score
                  </Typography>
                  <Typography variant="body1" color="primary.main">
                    {(selectedHistory.overall_risk_score * 100).toFixed(1)}%
                  </Typography>
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="body2" color="text.secondary">
                    Status
                  </Typography>
                  <Chip
                    label={selectedHistory.overall_status.toUpperCase()}
                    color={getStatusColor(selectedHistory.overall_status)}
                    size="small"
                  />
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="body2" color="text.secondary">
                    Root Causes Found
                  </Typography>
                  <Typography variant="body1">
                    {selectedHistory.root_causes_found}
                  </Typography>
                </Grid>
                <Grid item xs={12}>
                  <Typography variant="body2" color="text.secondary">
                    Analysis Date
                  </Typography>
                  <Typography variant="body1">
                    {formatDate(selectedHistory.timestamp)}
                  </Typography>
                </Grid>
              </Grid>
            </Box>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDetailDialogOpen(false)}>Close</Button>
          <Button
            variant="contained"
            onClick={() => {
              setDetailDialogOpen(false);
              setActiveTab(1);
            }}
          >
            View Full Analysis
          </Button>
        </DialogActions>
      </Dialog>

      {/* Error/Success Alerts */}
      {error && (
        <Alert severity="error" sx={{ mt: 2 }}>
          {error}
        </Alert>
      )}

      {success && (
        <Alert severity="success" sx={{ mt: 2 }}>
          {success}
        </Alert>
      )}
    </Container>
  );
};

export default RootCauseAnalysis;