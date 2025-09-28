"use client"

import React, { useState, useRef, useEffect } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { FileText, Upload, Download, Trash2, FolderOpen, Loader2, AlertCircle } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"

interface FileItem {
  id: string
  name: string
  type: 'dataset' | 'model'
  size: string
  uploadedAt: string
  status: 'uploaded' | 'processing' | 'ready'
  filepath?: string
  size_bytes?: number
}

const API_BASE = 'http://localhost:5000/api/v1';

export default function FilesPage() {
  const [selectedOption, setSelectedOption] = useState<'dataset' | 'model'>('dataset')
  const [files, setFiles] = useState<FileItem[]>([])
  const [uploading, setUploading] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    loadFilesFromBackend();
  }, [])

  const loadFilesFromBackend = async () => {
    try {
      setLoading(true);
      const response = await fetch(`${API_BASE}/files`);
      if (response.ok) {
        const data = await response.json();
        if (data.success) {
          const transformedFiles = data.files.map((file: any) => ({
            id: file.id,
            name: file.name,
            type: file.type,
            size: file.size,
            uploadedAt: file.uploadedAt,
            status: 'ready',
            filepath: file.filepath,
            size_bytes: file.size_bytes
          }));
          setFiles(transformedFiles);
        }
      }
    } catch (error) {
      console.error('Error loading files:', error);
      setError('Failed to load files');
    } finally {
      setLoading(false);
    }
  }

  const handleFileSelect = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = event.target.files;
    if (!selectedFiles || selectedFiles.length === 0) return;

    setUploading(true);
    setError('');
    setSuccess('');

    try {
      for (const file of Array.from(selectedFiles)) {
        await uploadFileToBackend(file);
      }
      
      await loadFilesFromBackend();
      setSuccess(`Successfully uploaded ${selectedFiles.length} ${selectedOption}(s)`);
      
    } catch (error: any) {
      console.error('Upload failed:', error);
      setError(error.message || 'File upload failed. Please try again.');
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  }

  const uploadFileToBackend = async (file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('type', selectedOption);

    const response = await fetch(`${API_BASE}/files/upload`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.error || 'Upload failed');
    }

    return await response.json();
  }

  const triggerFileInput = () => {
    if (fileInputRef.current) {
      fileInputRef.current.click();
    }
  }

  const handleDeleteFile = async (id: string) => {
    try {
      const response = await fetch(`${API_BASE}/files/${id}`, {
        method: 'DELETE'
      });

      if (response.ok) {
        setFiles(prev => prev.filter(file => file.id !== id));
        setSuccess('File deleted successfully');
      } else {
        const errorData = await response.json();
        throw new Error(errorData.error || 'Delete failed');
      }
    } catch (error: any) {
      console.error('Delete failed:', error);
      setError(error.message || 'Failed to delete file');
    }
  }

  const handleDownloadFile = async (fileItem: FileItem) => {
    try {
      const response = await fetch(`${API_BASE}/files/${fileItem.id}/download`);
      
      if (response.ok) {
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = fileItem.name;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);
      } else {
        throw new Error('Download failed');
      }
    } catch (error: any) {
      console.error('Download failed:', error);
      setError(error.message || 'Failed to download file');
    }
  }

  const getFileAcceptString = () => {
    return selectedOption === 'dataset' 
      ? '.csv,.json,.xlsx,.xls,.txt,.tsv'
      : '.pkl,.h5,.pt,.onnx,.joblib,.pb,.tflite,.sav,.model'
  }

  const getFileTypeDescription = () => {
    return selectedOption === 'dataset' 
      ? 'CSV, JSON, Excel, TXT, TSV files supported' 
      : 'PKL, H5, PyTorch, ONNX, Joblib, TensorFlow models supported'
  }

  const datasetsCount = files.filter(f => f.type === 'dataset').length;
  const modelsCount = files.filter(f => f.type === 'model').length;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Files Management</h1>
          <p className="text-muted-foreground">Upload and manage your datasets and models</p>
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
          <AlertDescription className="text-green-800">{success}</AlertDescription>
        </Alert>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Upload Section */}
        <Card className="lg:col-span-1">
          <CardHeader>
            <CardTitle>Upload Files</CardTitle>
            <CardDescription>Choose between dataset or model upload</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex gap-2">
              <Button
                variant={selectedOption === 'dataset' ? 'default' : 'outline'}
                onClick={() => setSelectedOption('dataset')}
                className="flex-1"
              >
                Dataset
              </Button>
              <Button
                variant={selectedOption === 'model' ? 'default' : 'outline'}
                onClick={() => setSelectedOption('model')}
                className="flex-1"
              >
                Model
              </Button>
            </div>

            <div className="border-2 border-dashed border-border rounded-lg p-6 text-center">
              <FolderOpen className="w-12 h-12 text-muted-foreground mx-auto mb-3" />
              <p className="text-sm text-muted-foreground mb-3">
                Upload {selectedOption === 'dataset' ? 'dataset' : 'model'} files
              </p>
              
              <input
                ref={fileInputRef}
                type="file"
                accept={getFileAcceptString()}
                onChange={handleFileSelect}
                className="hidden"
                multiple
                disabled={uploading}
              />
              
              <Button 
                variant="outline" 
                className="cursor-pointer"
                onClick={triggerFileInput}
                disabled={uploading}
              >
                {uploading ? (
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                ) : (
                  <Upload className="w-4 h-4 mr-2" />
                )}
                {uploading ? 'Uploading...' : 'Choose File from PC'}
              </Button>
              
              <p className="text-xs text-muted-foreground mt-2">
                {getFileTypeDescription()}
              </p>
              <p className="text-xs text-muted-foreground mt-1">
                Max file size: 100MB
              </p>
            </div>

            {/* File type tips */}
            <div className="bg-blue-50 p-3 rounded-lg">
              <p className="text-xs text-blue-800 font-medium mb-1">
                {selectedOption === 'dataset' ? 'Dataset Tips:' : 'Model Tips:'}
              </p>
              <p className="text-xs text-blue-700">
                {selectedOption === 'dataset' 
                  ? 'Ensure your dataset has a header row and consistent formatting.'
                  : 'Supported: Scikit-learn (.pkl), TensorFlow (.h5, .pb), PyTorch (.pt), ONNX (.onnx)'}
              </p>
            </div>
          </CardContent>
        </Card>

        {/* Files List */}
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Uploaded Files</CardTitle>
            <CardDescription>
              {loading ? (
                'Loading files...'
              ) : (
                `Total: ${files.length} files • Datasets: ${datasetsCount} • Models: ${modelsCount}`
              )}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-4">
              {loading ? (
                <div className="text-center py-8">
                  <Loader2 className="w-8 h-8 text-muted-foreground mx-auto mb-3 animate-spin" />
                  <p className="text-muted-foreground">Loading files...</p>
                </div>
              ) : files.length === 0 ? (
                <div className="text-center py-8">
                  <FileText className="w-12 h-12 text-muted-foreground mx-auto mb-3" />
                  <p className="text-muted-foreground">No files uploaded yet</p>
                  <p className="text-sm text-muted-foreground mt-1">
                    Select file type and click "Choose File from PC" to upload
                  </p>
                </div>
              ) : (
                <div className="space-y-3">
                  {files.map((file) => (
                    <div key={file.id} className="flex items-center justify-between p-4 border rounded-lg hover:bg-gray-50 transition-colors">
                      <div className="flex items-center space-x-3">
                        <div className={`p-2 rounded ${
                          file.type === 'dataset' ? 'bg-blue-100' : 'bg-green-100'
                        }`}>
                          <FileText className={`w-4 h-4 ${
                            file.type === 'dataset' ? 'text-blue-600' : 'text-green-600'
                          }`} />
                        </div>
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center space-x-2 mb-1">
                            <span className="font-medium truncate">{file.name}</span>
                            <span className={`px-2 py-1 text-xs rounded-full flex-shrink-0 ${
                              file.status === 'ready' ? 'bg-green-100 text-green-800' :
                              file.status === 'processing' ? 'bg-yellow-100 text-yellow-800' :
                              'bg-blue-100 text-blue-800'
                            }`}>
                              {file.type} • {file.status}
                            </span>
                          </div>
                          <div className="text-sm text-muted-foreground">
                            {file.size} • Uploaded {new Date(file.uploadedAt).toLocaleDateString()}
                          </div>
                        </div>
                      </div>
                      <div className="flex items-center space-x-2 flex-shrink-0">
                        <Button 
                          variant="outline" 
                          size="sm"
                          onClick={() => handleDownloadFile(file)}
                          title="Download file"
                        >
                          <Download className="w-4 h-4" />
                        </Button>
                        <Button 
                          variant="outline" 
                          size="sm"
                          onClick={() => handleDeleteFile(file.id)}
                          title="Delete file"
                        >
                          <Trash2 className="w-4 h-4" />
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  )
}