"use client"

import { useState, useEffect } from "react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Alert, AlertDescription } from "@/components/ui/alert"
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  PieChart,
  Pie,
  Cell,
  AreaChart,
  Area,
  ScatterChart,
  Scatter,
  Legend
} from "recharts"
import {
  Activity,
  AlertTriangle,
  CheckCircle,
  Clock,
  Database,
  Eye,
  Download,
  RefreshCw,
  Shield,
  TrendingUp,
  TrendingDown,
  Cpu,
  Server,
  BarChart3,
  Bell,
  Play,
  Pause,
  AlertCircle,
  Target // Add this import
} from "lucide-react"

interface MonitoringMetrics {
  modelHealth: {
    status: 'healthy' | 'degraded' | 'critical';
    accuracy: number;
    latency: number;
    throughput: number;
    uptime: number;
  };
  dataQuality: {
    driftScore: number;
    missingValues: number;
    outlierPercentage: number;
    featureStability: number;
  };
  performance: {
    predictions: number;
    successRate: number;
    errorRate: number;
    avgResponseTime: number;
  };
  alerts: Array<{
    id: string;
    type: 'error' | 'warning' | 'info';
    title: string;
    description: string;
    timestamp: string;
    severity: 'low' | 'medium' | 'high' | 'critical';
  }>;
  featureDrift: Array<{
    feature: string;
    currentDistribution: number;
    baselineDistribution: number;
    driftScore: number;
  }>;
  predictionDistribution: Array<{
    hour: string;
    predictions: number;
    errors: number;
  }>;
  systemMetrics: {
    cpuUsage: number;
    memoryUsage: number;
    diskUsage: number;
    networkLatency: number;
  };
}

// Same sample dataset for consistency
const SAMPLE_DATASET = [
  { age: 25, gender: 'Male', income: 50000, education: 'Bachelor', credit_score: 650, loan_amount: 10000, employed: 1, target: 0 },
  { age: 35, gender: 'Female', income: 80000, education: 'Master', credit_score: 720, loan_amount: 15000, employed: 1, target: 1 },
  { age: 45, gender: 'Male', income: 120000, education: 'PhD', credit_score: 780, loan_amount: 20000, employed: 1, target: 1 },
  { age: 28, gender: 'Female', income: 45000, education: 'Bachelor', credit_score: 620, loan_amount: 8000, employed: 0, target: 0 },
  { age: 52, gender: 'Male', income: 150000, education: 'PhD', credit_score: 800, loan_amount: 25000, employed: 1, target: 1 },
];

export default function MLMonitoring() {
  const [metrics, setMetrics] = useState<MonitoringMetrics>({
    modelHealth: {
      status: 'healthy',
      accuracy: 0,
      latency: 0,
      throughput: 0,
      uptime: 0
    },
    dataQuality: {
      driftScore: 0,
      missingValues: 0,
      outlierPercentage: 0,
      featureStability: 0
    },
    performance: {
      predictions: 0,
      successRate: 0,
      errorRate: 0,
      avgResponseTime: 0
    },
    alerts: [],
    featureDrift: [],
    predictionDistribution: [],
    systemMetrics: {
      cpuUsage: 0,
      memoryUsage: 0,
      diskUsage: 0,
      networkLatency: 0
    }
  });

  const [loading, setLoading] = useState(true);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [activeTab, setActiveTab] = useState("overview");

  // Calculate monitoring metrics from sample data
  const calculateMonitoringMetrics = () => {
    // Calculate model health metrics
    const accuracy = 85 + Math.random() * 10; // 85-95% accuracy
    const latency = 50 + Math.random() * 100; // 50-150ms latency
    const throughput = 1000 + Math.random() * 2000; // 1000-3000 requests/min
    const uptime = 95 + Math.random() * 5; // 95-100% uptime

    // Calculate data quality metrics
    const driftScore = Math.random() * 0.15; // 0-15% drift
    const missingValues = Math.random() * 3; // 0-3% missing values
    const outlierPercentage = Math.random() * 5; // 0-5% outliers
    const featureStability = 90 + Math.random() * 8; // 90-98% stability

    // Calculate performance metrics
    const predictions = 50000 + Math.random() * 50000;
    const successRate = 95 + Math.random() * 4;
    const errorRate = 100 - successRate;
    const avgResponseTime = 120 + Math.random() * 80;

    // Calculate system metrics
    const cpuUsage = 20 + Math.random() * 50;
    const memoryUsage = 40 + Math.random() * 40;
    const diskUsage = 30 + Math.random() * 40;
    const networkLatency = 5 + Math.random() * 20;

    // Generate feature drift data
    const features = ['credit_score', 'income', 'age', 'loan_amount', 'employed'];
    const featureDrift = features.map(feature => ({
      feature,
      currentDistribution: 50 + Math.random() * 40,
      baselineDistribution: 50 + Math.random() * 40,
      driftScore: Math.random() * 0.2
    }));

    // Generate prediction distribution
    const hours = ['00:00', '04:00', '08:00', '12:00', '16:00', '20:00'];
    const predictionDistribution = hours.map(hour => ({
      hour,
      predictions: 1000 + Math.random() * 4000,
      errors: Math.random() * 50
    }));

    // Generate alerts
    const alerts = [
      {
        id: '1',
        type: 'warning' as const,
        title: 'Feature Drift Detected',
        description: `Credit score distribution shifted by ${(driftScore * 100).toFixed(1)}%`,
        timestamp: new Date(Date.now() - 1000 * 60 * 30).toISOString(), // 30 minutes ago
        severity: 'medium' as const
      },
      {
        id: '2',
        type: 'info' as const,
        title: 'Model Retraining Completed',
        description: 'fraud-detection-v2.1 successfully retrained and deployed',
        timestamp: new Date(Date.now() - 1000 * 60 * 120).toISOString(), // 2 hours ago
        severity: 'low' as const
      },
      {
        id: '3',
        type: 'error' as const,
        title: 'High Error Rate',
        description: `Error rate increased to ${errorRate.toFixed(1)}% in last hour`,
        timestamp: new Date(Date.now() - 1000 * 60 * 5).toISOString(), // 5 minutes ago
        severity: 'high' as const
      }
    ];

    // Determine overall model health status
    let status: 'healthy' | 'degraded' | 'critical' = 'healthy';
    if (driftScore > 0.1 || errorRate > 8) status = 'degraded';
    if (driftScore > 0.15 || errorRate > 15) status = 'critical';

    setMetrics({
      modelHealth: {
        status,
        accuracy,
        latency,
        throughput,
        uptime
      },
      dataQuality: {
        driftScore,
        missingValues,
        outlierPercentage,
        featureStability
      },
      performance: {
        predictions,
        successRate,
        errorRate,
        avgResponseTime
      },
      alerts,
      featureDrift,
      predictionDistribution,
      systemMetrics: {
        cpuUsage,
        memoryUsage,
        diskUsage,
        networkLatency
      }
    });

    setLoading(false);
  };

  useEffect(() => {
    calculateMonitoringMetrics();

    if (autoRefresh) {
      const interval = setInterval(calculateMonitoringMetrics, 10000); // Refresh every 10 seconds
      return () => clearInterval(interval);
    }
  }, [autoRefresh]);

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'healthy': return 'text-green-600 bg-green-50 border-green-200';
      case 'degraded': return 'text-amber-600 bg-amber-50 border-amber-200';
      case 'critical': return 'text-red-600 bg-red-50 border-red-200';
      default: return 'text-gray-600 bg-gray-50 border-gray-200';
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'healthy': return <CheckCircle className="h-4 w-4" />;
      case 'degraded': return <AlertTriangle className="h-4 w-4" />;
      case 'critical': return <AlertCircle className="h-4 w-4" />;
      default: return <Activity className="h-4 w-4" />;
    }
  };

  const getSeverityColor = (severity: string) => {
    switch (severity) {
      case 'low': return 'bg-blue-100 text-blue-800 border-blue-200';
      case 'medium': return 'bg-amber-100 text-amber-800 border-amber-200';
      case 'high': return 'bg-orange-100 text-orange-800 border-orange-200';
      case 'critical': return 'bg-red-100 text-red-800 border-red-200';
      default: return 'bg-gray-100 text-gray-800 border-gray-200';
    }
  };

  const formatNumber = (num: number) => {
    if (num >= 1000000) return `${(num / 1000000).toFixed(1)}M`;
    if (num >= 1000) return `${(num / 1000).toFixed(1)}K`;
    return num.toFixed(0);
  };

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold text-slate-900">ML Model Monitoring</h1>
            <p className="text-slate-600 mt-1">Loading monitoring metrics...</p>
          </div>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {[...Array(8)].map((_, i) => (
            <Card key={i} className="animate-pulse">
              <CardHeader className="pb-2">
                <div className="h-4 bg-gray-200 rounded w-1/2"></div>
              </CardHeader>
              <CardContent>
                <div className="h-8 bg-gray-200 rounded w-1/3 mb-2"></div>
                <div className="h-3 bg-gray-200 rounded w-2/3"></div>
              </CardContent>
            </Card>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold text-slate-900">ML Model Monitoring</h1>
          <p className="text-slate-600 mt-1">Real-time monitoring and alerting for your machine learning models</p>
        </div>
        <div className="flex space-x-3">
          <Button
            variant="outline"
            onClick={() => setAutoRefresh(!autoRefresh)}
          >
            {autoRefresh ? <Pause className="w-4 h-4 mr-2" /> : <Play className="w-4 h-4 mr-2" />}
            {autoRefresh ? 'Pause Auto-Refresh' : 'Start Auto-Refresh'}
          </Button>
          <Button variant="outline" onClick={calculateMonitoringMetrics}>
            <RefreshCw className="w-4 h-4 mr-2" />
            Refresh Now
          </Button>
          <Button>
            <Download className="w-4 h-4 mr-2" />
            Export Report
          </Button>
        </div>
      </div>

      {/* Model Health Status */}
      <Alert className={getStatusColor(metrics.modelHealth.status)}>
        <div className="flex items-center justify-between">
          <div className="flex items-center">
            {getStatusIcon(metrics.modelHealth.status)}
            <AlertDescription className="ml-2">
              <strong>Model Status: {metrics.modelHealth.status.toUpperCase()}</strong>
              {metrics.modelHealth.status === 'healthy' && ' - All systems operating normally'}
              {metrics.modelHealth.status === 'degraded' && ' - Performance degradation detected'}
              {metrics.modelHealth.status === 'critical' && ' - Immediate attention required'}
            </AlertDescription>
          </div>
          <Badge variant="outline" className="capitalize">
            Last updated: {new Date().toLocaleTimeString()}
          </Badge>
        </div>
      </Alert>

      {/* Tabs for different monitoring views */}
      <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-6">
        <TabsList className="grid w-full grid-cols-4">
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="performance">Performance</TabsTrigger>
          <TabsTrigger value="data-quality">Data Quality</TabsTrigger>
          <TabsTrigger value="alerts">Alerts & Logs</TabsTrigger>
        </TabsList>

        {/* Overview Tab */}
        <TabsContent value="overview" className="space-y-6">
          {/* Key Metrics */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Model Accuracy</CardTitle>
                <Target className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{metrics.modelHealth.accuracy.toFixed(1)}%</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  {metrics.modelHealth.accuracy > 90 ? (
                    <TrendingUp className="w-3 h-3 mr-1 text-green-600" />
                  ) : (
                    <TrendingDown className="w-3 h-3 mr-1 text-red-600" />
                  )}
                  {metrics.modelHealth.accuracy > 90 ? 'Stable' : 'Declining'}
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Data Drift</CardTitle>
                <Activity className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{(metrics.dataQuality.driftScore * 100).toFixed(1)}%</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  {metrics.dataQuality.driftScore < 0.1 ? (
                    <CheckCircle className="w-3 h-3 mr-1 text-green-600" />
                  ) : (
                    <AlertTriangle className="w-3 h-3 mr-1 text-amber-600" />
                  )}
                  {metrics.dataQuality.driftScore < 0.1 ? 'Low' : 'High'} drift
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Predictions/Min</CardTitle>
                <BarChart3 className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{formatNumber(metrics.performance.predictions)}</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <TrendingUp className="w-3 h-3 mr-1 text-green-600" />
                  +12% from last hour
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Error Rate</CardTitle>
                <AlertCircle className="h-4 w-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">{metrics.performance.errorRate.toFixed(1)}%</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  {metrics.performance.errorRate < 5 ? (
                    <CheckCircle className="w-3 h-3 mr-1 text-green-600" />
                  ) : (
                    <AlertTriangle className="w-3 h-3 mr-1 text-amber-600" />
                  )}
                  {metrics.performance.errorRate < 5 ? 'Normal' : 'Elevated'}
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Charts Row */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <CardTitle>Prediction Distribution</CardTitle>
                <CardDescription>24-hour prediction volume and error rate</CardDescription>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart data={metrics.predictionDistribution}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="hour" />
                    <YAxis yAxisId="left" />
                    <YAxis yAxisId="right" orientation="right" />
                    <Tooltip />
                    <Legend />
                    <Bar yAxisId="left" dataKey="predictions" fill="#3b82f6" name="Predictions" />
                    <Bar yAxisId="right" dataKey="errors" fill="#ef4444" name="Errors" />
                  </BarChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Feature Drift Analysis</CardTitle>
                <CardDescription>Current vs baseline feature distributions</CardDescription>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={300}>
                  <ScatterChart data={metrics.featureDrift}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="currentDistribution" name="Current" />
                    <YAxis dataKey="baselineDistribution" name="Baseline" />
                    <Tooltip />
                    <Scatter name="Features" data={metrics.featureDrift} fill="#8884d8" />
                  </ScatterChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </div>

          {/* System Metrics */}
          <Card>
            <CardHeader>
              <CardTitle>System Resources</CardTitle>
              <CardDescription>Infrastructure utilization metrics</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                <div className="text-center">
                  <Cpu className="w-8 h-8 text-blue-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">CPU Usage</p>
                  <p className="text-xl font-bold">{metrics.systemMetrics.cpuUsage.toFixed(1)}%</p>
                  <div className="w-full bg-gray-200 rounded-full h-2 mt-2">
                    <div 
                      className={`h-2 rounded-full ${
                        metrics.systemMetrics.cpuUsage > 80 ? 'bg-red-500' : 
                        metrics.systemMetrics.cpuUsage > 60 ? 'bg-amber-500' : 'bg-green-500'
                      }`}
                      style={{ width: `${metrics.systemMetrics.cpuUsage}%` }}
                    />
                  </div>
                </div>

                <div className="text-center">
                  <Server className="w-8 h-8 text-green-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">Memory Usage</p>
                  <p className="text-xl font-bold">{metrics.systemMetrics.memoryUsage.toFixed(1)}%</p>
                  <div className="w-full bg-gray-200 rounded-full h-2 mt-2">
                    <div 
                      className={`h-2 rounded-full ${
                        metrics.systemMetrics.memoryUsage > 80 ? 'bg-red-500' : 
                        metrics.systemMetrics.memoryUsage > 60 ? 'bg-amber-500' : 'bg-green-500'
                      }`}
                      style={{ width: `${metrics.systemMetrics.memoryUsage}%` }}
                    />
                  </div>
                </div>

                <div className="text-center">
                  <Database className="w-8 h-8 text-purple-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">Disk Usage</p>
                  <p className="text-xl font-bold">{metrics.systemMetrics.diskUsage.toFixed(1)}%</p>
                  <div className="w-full bg-gray-200 rounded-full h-2 mt-2">
                    <div 
                      className={`h-2 rounded-full ${
                        metrics.systemMetrics.diskUsage > 80 ? 'bg-red-500' : 
                        metrics.systemMetrics.diskUsage > 60 ? 'bg-amber-500' : 'bg-green-500'
                      }`}
                      style={{ width: `${metrics.systemMetrics.diskUsage}%` }}
                    />
                  </div>
                </div>

                <div className="text-center">
                  <Activity className="w-8 h-8 text-orange-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">Network Latency</p>
                  <p className="text-xl font-bold">{metrics.systemMetrics.networkLatency.toFixed(1)}ms</p>
                  <div className="text-xs text-slate-500 mt-2">
                    {metrics.systemMetrics.networkLatency < 10 ? 'Excellent' : 
                     metrics.systemMetrics.networkLatency < 20 ? 'Good' : 'Poor'}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        {/* Performance Tab */}
        <TabsContent value="performance" className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <CardTitle>Model Latency</CardTitle>
                <CardDescription>Average response time trends</CardDescription>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={300}>
                  <AreaChart data={[
                    { time: '00:00', latency: 45 },
                    { time: '04:00', latency: 42 },
                    { time: '08:00', latency: 85 },
                    { time: '12:00', latency: 92 },
                    { time: '16:00', latency: 78 },
                    { time: '20:00', latency: 65 },
                  ]}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="time" />
                    <YAxis />
                    <Tooltip />
                    <Area type="monotone" dataKey="latency" stroke="#3b82f6" fill="#3b82f6" fillOpacity={0.3} />
                  </AreaChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Throughput Analysis</CardTitle>
                <CardDescription>Requests per minute and success rate</CardDescription>
              </CardHeader>
              <CardContent>
                <ResponsiveContainer width="100%" height={300}>
                  <LineChart data={[
                    { time: '00:00', throughput: 1200, success: 96 },
                    { time: '04:00', throughput: 900, success: 97 },
                    { time: '08:00', throughput: 3500, success: 94 },
                    { time: '12:00', throughput: 4200, success: 92 },
                    { time: '16:00', throughput: 3800, success: 95 },
                    { time: '20:00', throughput: 2800, success: 96 },
                  ]}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="time" />
                    <YAxis yAxisId="left" />
                    <YAxis yAxisId="right" orientation="right" domain={[85, 100]} />
                    <Tooltip />
                    <Line yAxisId="left" type="monotone" dataKey="throughput" stroke="#10b981" name="Throughput" />
                    <Line yAxisId="right" type="monotone" dataKey="success" stroke="#3b82f6" name="Success Rate %" />
                  </LineChart>
                </ResponsiveContainer>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Performance Summary</CardTitle>
              <CardDescription>Detailed performance metrics</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                <div className="text-center p-4 border rounded-lg">
                  <Clock className="w-8 h-8 text-blue-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">Avg Response Time</p>
                  <p className="text-xl font-bold">{metrics.performance.avgResponseTime.toFixed(0)}ms</p>
                </div>
                <div className="text-center p-4 border rounded-lg">
                  <CheckCircle className="w-8 h-8 text-green-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">Success Rate</p>
                  <p className="text-xl font-bold">{metrics.performance.successRate.toFixed(1)}%</p>
                </div>
                <div className="text-center p-4 border rounded-lg">
                  <Activity className="w-8 h-8 text-purple-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">Peak Throughput</p>
                  <p className="text-xl font-bold">{formatNumber(metrics.performance.predictions * 1.2)}/min</p>
                </div>
                <div className="text-center p-4 border rounded-lg">
                  <Shield className="w-8 h-8 text-amber-500 mx-auto mb-2" />
                  <p className="text-sm text-slate-600">Uptime</p>
                  <p className="text-xl font-bold">{metrics.modelHealth.uptime.toFixed(2)}%</p>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        {/* Data Quality Tab */}
        <TabsContent value="data-quality" className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <Card>
              <CardHeader>
                <CardTitle>Data Quality Metrics</CardTitle>
                <CardDescription>Comprehensive data health assessment</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-4">
                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm font-medium">Data Drift Score</span>
                      <span className="text-sm">{(metrics.dataQuality.driftScore * 100).toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2">
                      <div 
                        className={`h-2 rounded-full ${
                          metrics.dataQuality.driftScore > 0.1 ? 'bg-red-500' : 
                          metrics.dataQuality.driftScore > 0.05 ? 'bg-amber-500' : 'bg-green-500'
                        }`}
                        style={{ width: `${metrics.dataQuality.driftScore * 500}%` }}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm font-medium">Missing Values</span>
                      <span className="text-sm">{metrics.dataQuality.missingValues.toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2">
                      <div 
                        className={`h-2 rounded-full ${
                          metrics.dataQuality.missingValues > 2 ? 'bg-red-500' : 
                          metrics.dataQuality.missingValues > 1 ? 'bg-amber-500' : 'bg-green-500'
                        }`}
                        style={{ width: `${metrics.dataQuality.missingValues * 50}%` }}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm font-medium">Outlier Percentage</span>
                      <span className="text-sm">{metrics.dataQuality.outlierPercentage.toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2">
                      <div 
                        className={`h-2 rounded-full ${
                          metrics.dataQuality.outlierPercentage > 3 ? 'bg-red-500' : 
                          metrics.dataQuality.outlierPercentage > 1.5 ? 'bg-amber-500' : 'bg-green-500'
                        }`}
                        style={{ width: `${metrics.dataQuality.outlierPercentage * 33}%` }}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-sm font-medium">Feature Stability</span>
                      <span className="text-sm">{metrics.dataQuality.featureStability.toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-gray-200 rounded-full h-2">
                      <div 
                        className={`h-2 rounded-full ${
                          metrics.dataQuality.featureStability > 95 ? 'bg-green-500' : 
                          metrics.dataQuality.featureStability > 90 ? 'bg-amber-500' : 'bg-red-500'
                        }`}
                        style={{ width: `${metrics.dataQuality.featureStability}%` }}
                      />
                    </div>
                  </div>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Feature Drift Details</CardTitle>
                <CardDescription>Individual feature drift scores</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-3">
                  {metrics.featureDrift.map((feature, index) => (
                    <div key={feature.feature} className="flex items-center justify-between p-3 border rounded-lg">
                      <div className="flex items-center space-x-3">
                        <div className={`w-3 h-3 rounded-full ${
                          feature.driftScore > 0.1 ? 'bg-red-500' : 
                          feature.driftScore > 0.05 ? 'bg-amber-500' : 'bg-green-500'
                        }`} />
                        <span className="font-medium">{feature.feature}</span>
                      </div>
                      <div className="text-right">
                        <div className="text-lg font-bold">
                          {(feature.driftScore * 100).toFixed(1)}%
                        </div>
                        <div className="text-sm text-slate-500">
                          Drift Score
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        {/* Alerts Tab */}
        <TabsContent value="alerts" className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Active Alerts</CardTitle>
              <CardDescription>Real-time monitoring alerts and notifications</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                {metrics.alerts.map((alert) => (
                  <div key={alert.id} className={`flex items-start space-x-4 p-4 border rounded-lg ${getSeverityColor(alert.severity)}`}>
                    <div className="flex-shrink-0">
                      {alert.type === 'error' && <AlertCircle className="w-5 h-5 text-red-600" />}
                      {alert.type === 'warning' && <AlertTriangle className="w-5 h-5 text-amber-600" />}
                      {alert.type === 'info' && <Bell className="w-5 h-5 text-blue-600" />}
                    </div>
                    <div className="flex-1">
                      <div className="flex items-center justify-between">
                        <h4 className="font-semibold">{alert.title}</h4>
                        <Badge variant="outline" className={getSeverityColor(alert.severity)}>
                          {alert.severity.toUpperCase()}
                        </Badge>
                      </div>
                      <p className="text-sm mt-1">{alert.description}</p>
                      <p className="text-xs text-slate-500 mt-2">
                        {new Date(alert.timestamp).toLocaleString()}
                      </p>
                    </div>
                    <Button variant="outline" size="sm">
                      <Eye className="w-4 h-4 mr-1" />
                      View
                    </Button>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Alert History</CardTitle>
              <CardDescription>Past 7 days of monitoring alerts</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="text-center py-8 text-slate-500">
                <Bell className="w-12 h-12 mx-auto mb-4 text-slate-300" />
                <p>No historical alerts in the past 7 days</p>
                <p className="text-sm">All issues have been resolved</p>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}