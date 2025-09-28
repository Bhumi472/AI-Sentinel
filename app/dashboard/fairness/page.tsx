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
  TextField,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  Divider,
  IconButton,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  Slider,
  Switch,
  FormControlLabel
} from '@mui/material';
import {
  ExpandMore as ExpandMoreIcon,
  Warning as WarningIcon,
  CheckCircle as CheckCircleIcon,
  Error as ErrorIcon,
  TrendingUp as TrendingUpIcon,
  Balance as BalanceIcon,
  Visibility as ViewIcon,
  Download as DownloadIcon,
  Refresh as RefreshIcon,
  History as HistoryIcon,
  PlayArrow as PlayArrowIcon
} from '@mui/icons-material';

interface FairnessAnalysis {
  analysis_id: string;
  timestamp: string;
  overall_fairness_score: number;
  overall_status: 'fair' | 'warning' | 'biased';
  dataset_path: string;
  model_path?: string;
  sensitive_features: string[];
  target_column: string;
  metrics: {
    accuracy?: number;
    precision?: number;
    recall?: number;
    f1_score?: number;
  };
  feature_analyses: Array<{
    feature: string;
    fairness_score: number;
    status: 'fair' | 'warning' | 'biased';
    metrics: {
      demographic_parity: number;
      equalized_odds: number;
      disparate_impact: number;
      accuracy_equality: number;
    };
    subgroup_analysis: Array<{
      subgroup: string;
      size: number;
      positive_rate: number;
      accuracy: number;
      is_privileged: boolean;
    }>;
  }>;
  dataset_info: {
    rows: number;
    columns: number;
    sensitive_features_stats: Record<string, any>;
  };
}

interface HistoryItem {
  analysis_id: string;
  timestamp: string;
  dataset_file: string;
  model_file: string;
  sensitive_features: string[];
  overall_fairness_score: number;
  overall_status: 'fair' | 'warning' | 'biased';
}

// Enhanced sample dataset with more realistic distributions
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

const FairnessAnalysis: React.FC = () => {
  const [activeTab, setActiveTab] = useState(0);
  const [analysis, setAnalysis] = useState<FairnessAnalysis | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>('');
  const [success, setSuccess] = useState<string>('');
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<string>('sample_dataset');
  const [selectedModel, setSelectedModel] = useState<string>('logistic_regression');
  const [sensitiveFeatures, setSensitiveFeatures] = useState<string[]>(['gender', 'age_group']);
  const [targetColumn, setTargetColumn] = useState<string>('target');
  const [privilegedGroups, setPrivilegedGroups] = useState<Record<string, string>>({
    gender: 'Male',
    age_group: '25-40'
  });
  const [detailDialogOpen, setDetailDialogOpen] = useState(false);
  const [selectedHistory, setSelectedHistory] = useState<HistoryItem | null>(null);
  const [fairnessThreshold, setFairnessThreshold] = useState<number>(0.8);
  const [useSimulatedModel, setUseSimulatedModel] = useState<boolean>(true);

  // Load history from localStorage
  useEffect(() => {
    const savedHistory = localStorage.getItem('fairness_analysis_history');
    if (savedHistory) {
      setHistory(JSON.parse(savedHistory));
    }
  }, []);

  // Save history to localStorage
  const saveToHistory = (analysis: FairnessAnalysis) => {
    const historyItem: HistoryItem = {
      analysis_id: analysis.analysis_id,
      timestamp: analysis.timestamp,
      dataset_file: 'sample_dataset.csv',
      model_file: useSimulatedModel ? 'simulated_model' : 'logistic_regression',
      sensitive_features: analysis.sensitive_features,
      overall_fairness_score: analysis.overall_fairness_score,
      overall_status: analysis.overall_status
    };

    const newHistory = [historyItem, ...history.slice(0, 9)]; // Keep last 10 analyses
    setHistory(newHistory);
    localStorage.setItem('fairness_analysis_history', JSON.stringify(newHistory));
  };

  // Safe division function to avoid NaN
  const safeDivide = (numerator: number, denominator: number): number => {
    if (denominator === 0) return 0;
    return numerator / denominator;
  };

  // Calculate demographic parity difference
  const calculateDemographicParity = (predictions: number[], sensitiveAttr: string[], privilegedValue: string): number => {
    const privilegedGroup = sensitiveAttr.filter(val => val === privilegedValue);
    const unprivilegedGroup = sensitiveAttr.filter(val => val !== privilegedValue);
    
    if (privilegedGroup.length === 0 || unprivilegedGroup.length === 0) return 0;
    
    const privilegedPositive = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] === privilegedValue && pred === 1
    ).length;
    
    const unprivilegedPositive = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] !== privilegedValue && pred === 1
    ).length;
    
    const privilegedRate = safeDivide(privilegedPositive, privilegedGroup.length);
    const unprivilegedRate = safeDivide(unprivilegedPositive, unprivilegedGroup.length);
    
    return Math.abs(privilegedRate - unprivilegedRate);
  };

  // Calculate disparate impact ratio
  const calculateDisparateImpact = (predictions: number[], sensitiveAttr: string[], privilegedValue: string): number => {
    const privilegedGroup = sensitiveAttr.filter(val => val === privilegedValue);
    const unprivilegedGroup = sensitiveAttr.filter(val => val !== privilegedValue);
    
    if (privilegedGroup.length === 0 || unprivilegedGroup.length === 0) return 1;
    
    const privilegedPositive = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] === privilegedValue && pred === 1
    ).length;
    
    const unprivilegedPositive = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] !== privilegedValue && pred === 1
    ).length;
    
    const privilegedRate = safeDivide(privilegedPositive, privilegedGroup.length);
    const unprivilegedRate = safeDivide(unprivilegedPositive, unprivilegedGroup.length);
    
    if (unprivilegedRate === 0) return privilegedRate === 0 ? 1 : 0;
    if (privilegedRate === 0) return 0;
    
    const ratio = privilegedRate / unprivilegedRate;
    return Math.min(ratio, 1 / ratio); // Always return between 0 and 1
  };

  // Calculate accuracy equality difference
  const calculateAccuracyEquality = (predictions: number[], actuals: number[], sensitiveAttr: string[], privilegedValue: string): number => {
    const privilegedGroup = sensitiveAttr.filter(val => val === privilegedValue);
    const unprivilegedGroup = sensitiveAttr.filter(val => val !== privilegedValue);
    
    if (privilegedGroup.length === 0 || unprivilegedGroup.length === 0) return 0;
    
    const privilegedCorrect = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] === privilegedValue && pred === actuals[idx]
    ).length;
    
    const unprivilegedCorrect = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] !== privilegedValue && pred === actuals[idx]
    ).length;
    
    const privilegedAccuracy = safeDivide(privilegedCorrect, privilegedGroup.length);
    const unprivilegedAccuracy = safeDivide(unprivilegedCorrect, unprivilegedGroup.length);
    
    return Math.abs(privilegedAccuracy - unprivilegedAccuracy);
  };

  // Calculate equalized odds (simplified)
  const calculateEqualizedOdds = (predictions: number[], actuals: number[], sensitiveAttr: string[], privilegedValue: string): number => {
    // Calculate TPR difference
    const privilegedTP = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] === privilegedValue && pred === 1 && actuals[idx] === 1
    ).length;
    
    const unprivilegedTP = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] !== privilegedValue && pred === 1 && actuals[idx] === 1
    ).length;
    
    const privilegedActualPos = actuals.filter((act, idx) => 
      sensitiveAttr[idx] === privilegedValue && act === 1
    ).length;
    
    const unprivilegedActualPos = actuals.filter((act, idx) => 
      sensitiveAttr[idx] !== privilegedValue && act === 1
    ).length;
    
    const privilegedTPR = safeDivide(privilegedTP, privilegedActualPos);
    const unprivilegedTPR = safeDivide(unprivilegedTP, unprivilegedActualPos);
    const tprDiff = Math.abs(privilegedTPR - unprivilegedTPR);
    
    // Calculate FPR difference
    const privilegedFP = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] === privilegedValue && pred === 1 && actuals[idx] === 0
    ).length;
    
    const unprivilegedFP = predictions.filter((pred, idx) => 
      sensitiveAttr[idx] !== privilegedValue && pred === 1 && actuals[idx] === 0
    ).length;
    
    const privilegedActualNeg = actuals.filter((act, idx) => 
      sensitiveAttr[idx] === privilegedValue && act === 0
    ).length;
    
    const unprivilegedActualNeg = actuals.filter((act, idx) => 
      sensitiveAttr[idx] !== privilegedValue && act === 0
    ).length;
    
    const privilegedFPR = safeDivide(privilegedFP, privilegedActualNeg);
    const unprivilegedFPR = safeDivide(unprivilegedFP, unprivilegedActualNeg);
    const fprDiff = Math.abs(privilegedFPR - unprivilegedFPR);
    
    return Math.max(tprDiff, fprDiff);
  };

  // Generate simulated predictions with realistic bias
  const generatePredictions = (dataset: any[], feature: string, privilegedValue: string): number[] => {
    return dataset.map(row => {
      // Base probability based on credit score and income
      let baseProbability = 0.5;
      
      // Credit score influence (600-800 range)
      const creditInfluence = (row.credit_score - 600) / 200 * 0.3;
      
      // Income influence
      const incomeInfluence = Math.min(0.2, (row.income - 30000) / 200000 * 0.4);
      
      // Employment influence
      const employmentInfluence = row.employed ? 0.1 : -0.1;
      
      // Add bias based on sensitive feature
      let bias = 0;
      if (feature === 'gender') {
        bias = row.gender === privilegedValue ? 0.15 : -0.05;
      } else if (feature === 'age_group') {
        if (row.age_group === '18-29') bias = -0.1;
        else if (row.age_group === '30-39') bias = 0.1;
        else if (row.age_group === '40-49') bias = 0.05;
        else bias = 0.0;
      } else if (feature === 'education') {
        if (row.education === 'High School') bias = -0.1;
        else if (row.education === 'Bachelor') bias = 0.0;
        else if (row.education === 'Master') bias = 0.08;
        else bias = 0.12;
      }
      
      const finalProbability = Math.max(0.05, Math.min(0.95, 
        baseProbability + creditInfluence + incomeInfluence + employmentInfluence + bias
      ));
      
      return Math.random() < finalProbability ? 1 : 0;
    });
  };

  // Perform fairness analysis
  const performFairnessAnalysis = async (): Promise<FairnessAnalysis> => {
    return new Promise((resolve) => {
      setTimeout(() => {
        // Prepare dataset with additional features
        const preparedDataset = SAMPLE_DATASET.map(row => ({
          ...row,
          age_group: row.age < 30 ? '18-29' : row.age < 40 ? '30-39' : row.age < 50 ? '40-49' : '50+',
          education_level: row.education === 'High School' ? 1 : row.education === 'Bachelor' ? 2 : row.education === 'Master' ? 3 : 4
        }));

        const actuals = preparedDataset.map(row => row.target);
        
        const featureAnalyses = sensitiveFeatures.map(feature => {
          const predictions = generatePredictions(preparedDataset, feature, privilegedGroups[feature]);
          const featureValues = preparedDataset.map(row => row[feature as keyof typeof row] as string);
          const uniqueValues = [...new Set(featureValues)];
          
          // Calculate fairness metrics with safe calculations
          const demographicParity = calculateDemographicParity(predictions, featureValues, privilegedGroups[feature]);
          const disparateImpact = calculateDisparateImpact(predictions, featureValues, privilegedGroups[feature]);
          const accuracyEquality = calculateAccuracyEquality(predictions, actuals, featureValues, privilegedGroups[feature]);
          const equalizedOdds = calculateEqualizedOdds(predictions, actuals, featureValues, privilegedGroups[feature]);
          
          // Calculate fairness score (normalize all metrics to 0-1 scale)
          const fairnessScore = Math.max(0, Math.min(1,
            (1 - demographicParity) * 0.25 +      // Lower demographic parity diff is better
            disparateImpact * 0.25 +              // Higher disparate impact is better
            (1 - equalizedOdds) * 0.25 +          // Lower equalized odds diff is better
            (1 - accuracyEquality) * 0.25         // Lower accuracy equality diff is better
          ));
          
          const status = fairnessScore >= fairnessThreshold ? 'fair' : 
                        fairnessScore >= fairnessThreshold - 0.15 ? 'warning' : 'biased';
          
          // Subgroup analysis with safe calculations
          const subgroupAnalysis = uniqueValues.map(value => {
            const subgroupIndices = featureValues.map(val => val === value);
            const subgroupSize = subgroupIndices.filter(Boolean).length;
            
            const subgroupPredictions = predictions.filter((_, idx) => subgroupIndices[idx]);
            const subgroupActuals = actuals.filter((_, idx) => subgroupIndices[idx]);
            
            const positiveCount = subgroupPredictions.filter(pred => pred === 1).length;
            const correctCount = subgroupPredictions.filter((pred, idx) => pred === subgroupActuals[idx]).length;
            
            return {
              subgroup: value,
              size: subgroupSize,
              positive_rate: safeDivide(positiveCount, subgroupSize),
              accuracy: safeDivide(correctCount, subgroupSize),
              is_privileged: value === privilegedGroups[feature]
            };
          });
          
          return {
            feature,
            fairness_score: fairnessScore,
            status,
            metrics: {
              demographic_parity: demographicParity,
              equalized_odds: equalizedOdds,
              disparate_impact: disparateImpact,
              accuracy_equality: accuracyEquality
            },
            subgroup_analysis: subgroupAnalysis
          };
        });
        
        // Calculate overall fairness score
        const overallFairnessScore = featureAnalyses.length > 0 
          ? featureAnalyses.reduce((sum, analysis) => sum + analysis.fairness_score, 0) / featureAnalyses.length
          : 0;
          
        const overallStatus = overallFairnessScore >= fairnessThreshold ? 'fair' : 
                            overallFairnessScore >= fairnessThreshold - 0.15 ? 'warning' : 'biased';
        
        // Calculate model performance metrics with safe calculations
        const allPredictions = generatePredictions(preparedDataset, sensitiveFeatures[0], privilegedGroups[sensitiveFeatures[0]]);
        
        const correctPredictions = allPredictions.filter((pred, idx) => pred === actuals[idx]).length;
        const accuracy = safeDivide(correctPredictions, allPredictions.length);
        
        const truePositives = allPredictions.filter((pred, idx) => pred === 1 && actuals[idx] === 1).length;
        const falsePositives = allPredictions.filter((pred, idx) => pred === 1 && actuals[idx] === 0).length;
        const falseNegatives = allPredictions.filter((pred, idx) => pred === 0 && actuals[idx] === 1).length;
        
        const precision = safeDivide(truePositives, truePositives + falsePositives);
        const recall = safeDivide(truePositives, truePositives + falseNegatives);
        const f1_score = safeDivide(2 * precision * recall, precision + recall);
        
        const analysisResult: FairnessAnalysis = {
          analysis_id: `fairness_${Date.now()}`,
          timestamp: new Date().toISOString(),
          overall_fairness_score: overallFairnessScore,
          overall_status: overallStatus,
          dataset_path: 'sample_dataset.csv',
          model_path: useSimulatedModel ? 'simulated_model' : 'logistic_regression',
          sensitive_features: sensitiveFeatures,
          target_column: targetColumn,
          metrics: {
            accuracy,
            precision: isNaN(precision) ? 0 : precision,
            recall: isNaN(recall) ? 0 : recall,
            f1_score: isNaN(f1_score) ? 0 : f1_score
          },
          feature_analyses: featureAnalyses,
          dataset_info: {
            rows: preparedDataset.length,
            columns: Object.keys(preparedDataset[0]).length,
            sensitive_features_stats: sensitiveFeatures.reduce((stats, feature) => ({
              ...stats,
              [feature]: {
                unique_values: [...new Set(preparedDataset.map(row => row[feature as keyof typeof row]))].length,
                value_counts: preparedDataset.reduce((counts, row) => {
                  const value = row[feature as keyof typeof row];
                  counts[value] = (counts[value] || 0) + 1;
                  return counts;
                }, {} as Record<string, number>)
              }
            }), {})
          }
        };
        
        resolve(analysisResult);
      }, 2000);
    });
  };

  const handleRunAnalysis = async () => {
    if (!sensitiveFeatures.length) {
      setError('Please select at least one sensitive feature');
      return;
    }

    setLoading(true);
    setError('');
    setSuccess('');

    try {
      const analysisResult = await performFairnessAnalysis();
      setAnalysis(analysisResult);
      saveToHistory(analysisResult);
      setSuccess('Fairness analysis completed successfully!');
      setActiveTab(1); // Switch to results tab
    } catch (err) {
      setError('Failed to run analysis: ' + (err as Error).message);
    } finally {
      setLoading(false);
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
      configuration: {
        fairness_threshold: fairnessThreshold,
        sensitive_features: sensitiveFeatures,
        privileged_groups: privilegedGroups,
        use_simulated_model: useSimulatedModel
      }
    };
    
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `fairness_report_${analysis.analysis_id}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'fair': return 'success';
      case 'warning': return 'warning';
      case 'biased': return 'error';
      default: return 'default';
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'fair': return <CheckCircleIcon />;
      case 'warning': return <WarningIcon />;
      case 'biased': return <ErrorIcon />;
      default: return null;
    }
  };

  const formatDate = (timestamp: string) => {
    return new Date(timestamp).toLocaleString();
  };

  return (
    <Container maxWidth="xl" sx={{ py: 4 }}>
      <Typography variant="h4" gutterBottom sx={{ fontWeight: 'bold', color: 'primary.main' }}>
        <BalanceIcon sx={{ mr: 2, verticalAlign: 'middle' }} />
        Model Fairness Analysis
      </Typography>

      <Typography variant="body1" color="text.secondary" sx={{ mb: 4 }}>
        Analyze fairness metrics across sensitive features using in-browser analysis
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
              Fairness Analysis Configuration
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
                  Using built-in sample dataset with {SAMPLE_DATASET.length} credit applications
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

              <Grid item xs={12} md={6}>
                <FormControl fullWidth sx={{ mb: 2 }}>
                  <InputLabel>Sensitive Features</InputLabel>
                  <Select
                    multiple
                    value={sensitiveFeatures}
                    label="Sensitive Features"
                    onChange={(e) => setSensitiveFeatures(e.target.value as string[])}
                  >
                    <MenuItem value="gender">Gender</MenuItem>
                    <MenuItem value="age_group">Age Group</MenuItem>
                    <MenuItem value="education">Education Level</MenuItem>
                  </Select>
                </FormControl>
              </Grid>

              <Grid item xs={12} md={6}>
                <FormControl fullWidth sx={{ mb: 2 }}>
                  <InputLabel>Fairness Threshold</InputLabel>
                  <Select
                    value={fairnessThreshold}
                    label="Fairness Threshold"
                    onChange={(e) => setFairnessThreshold(e.target.value as number)}
                  >
                    <MenuItem value={0.7}>0.7 - Lenient</MenuItem>
                    <MenuItem value={0.8}>0.8 - Standard</MenuItem>
                    <MenuItem value={0.9}>0.9 - Strict</MenuItem>
                  </Select>
                </FormControl>
              </Grid>

              {/* Privileged Groups Configuration */}
              {sensitiveFeatures.map(feature => (
                <Grid item xs={12} md={6} key={feature}>
                  <FormControl fullWidth sx={{ mb: 2 }}>
                    <InputLabel>Privileged Group - {feature}</InputLabel>
                    <Select
                      value={privilegedGroups[feature] || ''}
                      label={`Privileged Group - ${feature}`}
                      onChange={(e) => setPrivilegedGroups(prev => ({
                        ...prev,
                        [feature]: e.target.value
                      }))}
                    >
                      {feature === 'gender' && (
                        <>
                          <MenuItem value="Male">Male</MenuItem>
                          <MenuItem value="Female">Female</MenuItem>
                        </>
                      )}
                      {feature === 'age_group' && (
                        <>
                          <MenuItem value="18-29">18-29</MenuItem>
                          <MenuItem value="30-39">30-39</MenuItem>
                          <MenuItem value="40-49">40-49</MenuItem>
                          <MenuItem value="50+">50+</MenuItem>
                        </>
                      )}
                      {feature === 'education' && (
                        <>
                          <MenuItem value="High School">High School</MenuItem>
                          <MenuItem value="Bachelor">Bachelor</MenuItem>
                          <MenuItem value="Master">Master</MenuItem>
                          <MenuItem value="PhD">PhD</MenuItem>
                        </>
                      )}
                    </Select>
                  </FormControl>
                </Grid>
              ))}

              <Grid item xs={12}>
                <FormControlLabel
                  control={
                    <Switch
                      checked={useSimulatedModel}
                      onChange={(e) => setUseSimulatedModel(e.target.checked)}
                    />
                  }
                  label="Use simulated model predictions (enables bias detection)"
                />
              </Grid>
            </Grid>

            <Box sx={{ display: 'flex', gap: 2, mt: 2, flexWrap: 'wrap' }}>
              <Button
                variant="contained"
                onClick={handleRunAnalysis}
                disabled={loading}
                startIcon={loading ? <CircularProgress size={20} /> : <PlayArrowIcon />}
              >
                {loading ? 'Analyzing...' : 'Run Fairness Analysis'}
              </Button>

              <Button
                variant="text"
                onClick={() => setActiveTab(2)}
                startIcon={<HistoryIcon />}
              >
                View History
              </Button>
            </Box>

            {/* Dataset Preview */}
            <Accordion sx={{ mt: 3 }}>
              <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Typography>Sample Dataset Preview</Typography>
              </AccordionSummary>
              <AccordionDetails>
                <TableContainer>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        {Object.keys(SAMPLE_DATASET[0]).map(key => (
                          <TableCell key={key}>{key}</TableCell>
                        ))}
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {SAMPLE_DATASET.slice(0, 5).map((row, index) => (
                        <TableRow key={index}>
                          {Object.values(row).map((value, cellIndex) => (
                            <TableCell key={cellIndex}>{value}</TableCell>
                          ))}
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </TableContainer>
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
                Fairness Analysis Results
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
                      {(analysis.overall_fairness_score * 100).toFixed(1)}%
                    </Typography>
                    <Chip
                      label={analysis.overall_status.toUpperCase()}
                      color={getStatusColor(analysis.overall_status)}
                      icon={getStatusIcon(analysis.overall_status)}
                    />
                    <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
                      Overall Fairness Score
                    </Typography>
                  </Box>
                </Grid>

                <Grid item xs={12} md={9}>
                  <Grid container spacing={2}>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Dataset
                      </Typography>
                      <Typography variant="body1">
                        Sample Credit Dataset
                      </Typography>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Rows × Columns
                      </Typography>
                      <Typography variant="body1">
                        {analysis.dataset_info.rows} × {analysis.dataset_info.columns}
                      </Typography>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Sensitive Features
                      </Typography>
                      <Typography variant="body1">
                        {analysis.sensitive_features.length}
                      </Typography>
                    </Grid>
                    <Grid item xs={6} sm={3}>
                      <Typography variant="body2" color="text.secondary">
                        Analysis Type
                      </Typography>
                      <Typography variant="body1">
                        {useSimulatedModel ? 'Simulated Model' : 'Statistical Analysis'}
                      </Typography>
                    </Grid>
                  </Grid>
                </Grid>
              </Grid>
            </Paper>

            {/* Feature-wise Analysis */}
            <Typography variant="h6" gutterBottom sx={{ mt: 3 }}>
              Feature-wise Fairness Analysis
            </Typography>

            {analysis.feature_analyses.map((featureAnalysis, index) => (
              <Accordion key={featureAnalysis.feature} sx={{ mb: 2 }}>
                <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                  <Box sx={{ display: 'flex', alignItems: 'center', width: '100%' }}>
                    <Typography variant="subtitle1" sx={{ flex: 1 }}>
                      {featureAnalysis.feature}
                    </Typography>
                    <Chip
                      label={`${(featureAnalysis.fairness_score * 100).toFixed(1)}%`}
                      color={getStatusColor(featureAnalysis.status)}
                      size="small"
                    />
                  </Box>
                </AccordionSummary>
                <AccordionDetails>
                  <Grid container spacing={3}>
                    <Grid item xs={12} md={6}>
                      <Typography variant="subtitle2" gutterBottom>
                        Fairness Metrics
                      </Typography>
                      <TableContainer>
                        <Table size="small">
                          <TableBody>
                            <TableRow>
                              <TableCell>Demographic Parity</TableCell>
                              <TableCell align="right">
                                {featureAnalysis.metrics.demographic_parity.toFixed(4)}
                              </TableCell>
                            </TableRow>
                            <TableRow>
                              <TableCell>Equalized Odds</TableCell>
                              <TableCell align="right">
                                {featureAnalysis.metrics.equalized_odds.toFixed(4)}
                              </TableCell>
                            </TableRow>
                            <TableRow>
                              <TableCell>Disparate Impact</TableCell>
                              <TableCell align="right">
                                {featureAnalysis.metrics.disparate_impact.toFixed(4)}
                              </TableCell>
                            </TableRow>
                            <TableRow>
                              <TableCell>Accuracy Equality</TableCell>
                              <TableCell align="right">
                                {featureAnalysis.metrics.accuracy_equality.toFixed(4)}
                              </TableCell>
                            </TableRow>
                          </TableBody>
                        </Table>
                      </TableContainer>
                    </Grid>

                    <Grid item xs={12} md={6}>
                      <Typography variant="subtitle2" gutterBottom>
                        Subgroup Analysis
                      </Typography>
                      <TableContainer>
                        <Table size="small">
                          <TableHead>
                            <TableRow>
                              <TableCell>Subgroup</TableCell>
                              <TableCell align="right">Size</TableCell>
                              <TableCell align="right">Positive Rate</TableCell>
                              <TableCell align="right">Accuracy</TableCell>
                            </TableRow>
                          </TableHead>
                          <TableBody>
                            {featureAnalysis.subgroup_analysis.map((subgroup) => (
                              <TableRow key={subgroup.subgroup}>
                                <TableCell>
                                  {subgroup.subgroup}
                                  {subgroup.is_privileged && (
                                    <Chip label="Privileged" size="small" sx={{ ml: 1 }} />
                                  )}
                                </TableCell>
                                <TableCell align="right">{subgroup.size}</TableCell>
                                <TableCell align="right">
                                  {(subgroup.positive_rate * 100).toFixed(1)}%
                                </TableCell>
                                <TableCell align="right">
                                  {(subgroup.accuracy * 100).toFixed(1)}%
                                </TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </TableContainer>
                    </Grid>
                  </Grid>
                </AccordionDetails>
              </Accordion>
            ))}

            {/* Model Performance Metrics */}
            {analysis.metrics && Object.keys(analysis.metrics).length > 0 && (
              <>
                <Divider sx={{ my: 3 }} />
                <Typography variant="h6" gutterBottom>
                  Model Performance
                </Typography>
                <Grid container spacing={2}>
                  {Object.entries(analysis.metrics).map(([metric, value]) => (
                    <Grid item xs={6} sm={3} key={metric}>
                      <Paper sx={{ p: 2, textAlign: 'center' }}>
                        <Typography variant="body2" color="text.secondary">
                          {metric.replace('_', ' ').toUpperCase()}
                        </Typography>
                        <Typography variant="h6" color="primary.main">
                          {typeof value === 'number' ? (value * 100).toFixed(1) + '%' : value}
                        </Typography>
                      </Paper>
                    </Grid>
                  ))}
                </Grid>
              </>
            )}
          </CardContent>
        </Card>
      )}

      {/* Tab 3: Analysis History */}
      {activeTab === 2 && (
        <Card>
          <CardContent>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
              <Typography variant="h5">
                Fairness Analysis History
              </Typography>
              <Button
                variant="outlined"
                startIcon={<RefreshIcon />}
                onClick={() => {
                  const savedHistory = localStorage.getItem('fairness_analysis_history');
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
                No fairness analysis history available. Run an analysis to see results here.
              </Typography>
            ) : (
              <TableContainer>
                <Table>
                  <TableHead>
                    <TableRow>
                      <TableCell>Timestamp</TableCell>
                      <TableCell>Dataset</TableCell>
                      <TableCell>Model</TableCell>
                      <TableCell>Sensitive Features</TableCell>
                      <TableCell align="center">Fairness Score</TableCell>
                      <TableCell align="center">Status</TableCell>
                      <TableCell align="center">Actions</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {history.map((item) => (
                      <TableRow key={item.analysis_id}>
                        <TableCell>{formatDate(item.timestamp)}</TableCell>
                        <TableCell>{item.dataset_file}</TableCell>
                        <TableCell>{item.model_file || 'Statistical'}</TableCell>
                        <TableCell>
                          {item.sensitive_features.slice(0, 2).join(', ')}
                          {item.sensitive_features.length > 2 && '...'}
                        </TableCell>
                        <TableCell align="center">
                          {(item.overall_fairness_score * 100).toFixed(1)}%
                        </TableCell>
                        <TableCell align="center">
                          <Chip
                            label={item.overall_status.toUpperCase()}
                            color={getStatusColor(item.overall_status)}
                            size="small"
                          />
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
                    Model
                  </Typography>
                  <Typography variant="body1">
                    {selectedHistory.model_file}
                  </Typography>
                </Grid>
                <Grid item xs={6}>
                  <Typography variant="body2" color="text.secondary">
                    Fairness Score
                  </Typography>
                  <Typography variant="body1" color="primary.main">
                    {(selectedHistory.overall_fairness_score * 100).toFixed(1)}%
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
                <Grid item xs={12}>
                  <Typography variant="body2" color="text.secondary">
                    Sensitive Features
                  </Typography>
                  <Typography variant="body1">
                    {selectedHistory.sensitive_features.join(', ')}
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

export default FairnessAnalysis;