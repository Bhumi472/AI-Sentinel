// components/data-preprocessing-dashboard.tsx
"use client"

import { useState } from "react"

export default function DataPreprocessingDashboard() {
  const [step, setStep] = useState<"upload" | "preprocess" | "results">("upload")
  const [file, setFile] = useState<File | null>(null)
  const [previewData, setPreviewData] = useState<any[]>([])
  const [processedData, setProcessedData] = useState<any[]>([])
  const [options, setOptions] = useState({
    missingValues: "mean", // mean, median, drop, zero
    removeDuplicates: true,
    normalize: false
  })

  // Handle file upload
  const handleFileUpload = (selectedFile: File) => {
    if (selectedFile && selectedFile.name.endsWith('.csv')) {
      setFile(selectedFile)
      
      // Simple preview reader
      const reader = new FileReader()
      reader.onload = (e) => {
        const text = e.target?.result as string
        const lines = text.split('\n').slice(0, 6) // First 5 rows
        const headers = lines[0]?.split(',') || []
        
        const data = lines.slice(1).map(line => {
          const values = line.split(',')
          const row: any = {}
          headers.forEach((header, i) => {
            row[header.trim()] = values[i]?.trim() || ''
          })
          return row
        }).filter(row => Object.keys(row).length > 0)
        
        setPreviewData(data)
        setStep("preprocess")
      }
      reader.readAsText(selectedFile)
    } else {
      alert("Please upload a CSV file")
    }
  }

  // Process data with selected options
  const processData = () => {
    if (!file) return

    const reader = new FileReader()
    reader.onload = (e) => {
      const text = e.target?.result as string
      const lines = text.split('\n').filter(line => line.trim())
      const headers = lines[0]?.split(',') || []
      
      let data = lines.slice(1).map(line => {
        const values = line.split(',')
        const row: any = {}
        headers.forEach((header, i) => {
          row[header.trim()] = values[i]?.trim() || ''
        })
        return row
      })

      // Apply preprocessing options
      data = handleMissingValues(data, options.missingValues)
      
      if (options.removeDuplicates) {
        data = removeDuplicates(data)
      }
      
      if (options.normalize) {
        data = normalizeData(data)
      }

      setProcessedData(data)
      setStep("results")
    }
    reader.readAsText(file)
  }

  // Missing values handler
  const handleMissingValues = (data: any[], method: string) => {
    return data.map(row => {
      const newRow = { ...row }
      Object.keys(newRow).forEach(key => {
        if (newRow[key] === '') {
          switch (method) {
            case 'mean':
              const numericValues = data
                .map(r => parseFloat(r[key]))
                .filter(n => !isNaN(n))
              newRow[key] = numericValues.length > 0 
                ? (numericValues.reduce((a, b) => a + b) / numericValues.length).toFixed(2)
                : 0
              break
            case 'median':
              const sortedValues = data
                .map(r => parseFloat(r[key]))
                .filter(n => !isNaN(n))
                .sort((a, b) => a - b)
              newRow[key] = sortedValues.length > 0 
                ? sortedValues[Math.floor(sortedValues.length / 2)]
                : 0
              break
            case 'zero':
              newRow[key] = 0
              break
            case 'drop':
              // row will be dropped later in filter
              break
            default:
              newRow[key] = ''
          }
        }
      })
      return newRow
    }).filter(row => {
      if (method === 'drop') {
        return !Object.values(row).some(val => val === '')
      }
      return true
    })
  }

  // Remove duplicates
  const removeDuplicates = (data: any[]) => {
    const seen = new Set()
    return data.filter(row => {
      const key = JSON.stringify(row)
      if (seen.has(key)) return false
      seen.add(key)
      return true
    })
  }

  // Normalize data
  const normalizeData = (data: any[]) => {
    if (data.length === 0) return data

    const numericColumns = Object.keys(data[0]).filter(key => 
      !isNaN(parseFloat(data[0][key])) && data[0][key] !== ''
    )

    numericColumns.forEach(column => {
      const values = data.map(row => parseFloat(row[column])).filter(n => !isNaN(n))
      if (values.length === 0) return

      const min = Math.min(...values)
      const max = Math.max(...values)
      
      if (max - min !== 0) {
        data.forEach(row => {
          const val = parseFloat(row[column])
          if (!isNaN(val)) {
            row[column] = ((val - min) / (max - min)).toFixed(4)
          }
        })
      }
    })

    return data
  }

  // Download processed data as CSV
  const downloadCSV = () => {
    if (!processedData || processedData.length === 0) return

    const headers = Object.keys(processedData[0])
    const rows = processedData.map(row => 
      headers.map(header => row[header]).join(",")
    )

    const csvContent = [headers.join(","), ...rows].join("\n")
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" })
    const url = URL.createObjectURL(blob)

    const link = document.createElement("a")
    link.href = url
    link.setAttribute("download", "processed_data.csv")
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  return (
    <div className="max-w-4xl mx-auto p-6">
      <h1 className="text-3xl font-bold mb-8">Data Preprocessing</h1>

      {/* Step Indicator */}
      <div className="flex mb-8 bg-gray-100 p-2 rounded-lg">
        <div className={`flex-1 text-center py-2 rounded ${step === "upload" ? "bg-blue-600 text-white" : "text-gray-600"}`}>
          1. Upload Data
        </div>
        <div className={`flex-1 text-center py-2 rounded ${step === "preprocess" ? "bg-blue-600 text-white" : "text-gray-600"}`}>
          2. Preprocess
        </div>
        <div className={`flex-1 text-center py-2 rounded ${step === "results" ? "bg-blue-600 text-white" : "text-gray-600"}`}>
          3. Results
        </div>
      </div>

      {/* Step 1: Upload */}
      {step === "upload" && (
        <div className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center">
          <input
            type="file"
            accept=".csv"
            onChange={(e) => e.target.files && handleFileUpload(e.target.files[0])}
            className="hidden"
            id="file-upload"
          />
          
          <div className="text-gray-600 mb-4">
            <svg className="w-16 h-16 mx-auto mb-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} 
                    d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
            </svg>
            <p className="text-lg font-semibold">Upload Your Dataset</p>
            <p className="text-sm">CSV files only</p>
          </div>
          
          <label 
            htmlFor="file-upload"
            className="bg-blue-600 text-white px-6 py-2 rounded-lg hover:bg-blue-700 cursor-pointer inline-block"
          >
            Choose CSV File
          </label>
        </div>
      )}

      {/* Step 2: Preprocessing Options */}
      {step === "preprocess" && (
        <div className="space-y-6">
          <div className="bg-white p-6 rounded-lg border">
            <h3 className="text-xl font-semibold mb-4">Data Preview (First 5 rows)</h3>
            <div className="overflow-x-auto">
              <table className="w-full border">
                <thead>
                  <tr className="bg-gray-50">
                    {previewData[0] && Object.keys(previewData[0]).map(key => (
                      <th key={key} className="border p-2 text-left">{key}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {previewData.map((row, i) => (
                    <tr key={i}>
                      {Object.values(row).map((value: any, j) => (
                        <td key={j} className="border p-2">{value}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="bg-white p-6 rounded-lg border">
            <h3 className="text-xl font-semibold mb-4">Preprocessing Options</h3>
            
            <div className="space-y-4">
              <div>
                <label className="block font-medium mb-2">Handle Missing Values:</label>
                <select 
                  value={options.missingValues}
                  onChange={(e) => setOptions({...options, missingValues: e.target.value})}
                  className="w-full p-2 border rounded"
                >
                  <option value="mean">Fill with Mean</option>
                  <option value="median">Fill with Median</option>
                  <option value="zero">Fill with Zero</option>
                  <option value="drop">Remove Rows</option>
                </select>
              </div>

              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  checked={options.removeDuplicates}
                  onChange={(e) => setOptions({...options, removeDuplicates: e.target.checked})}
                  className="w-4 h-4"
                />
                <label>Remove Duplicate Rows</label>
              </div>

              <div className="flex items-center space-x-2">
                <input
                  type="checkbox"
                  checked={options.normalize}
                  onChange={(e) => setOptions({...options, normalize: e.target.checked})}
                  className="w-4 h-4"
                />
                <label>Normalize Numerical Data (0-1)</label>
              </div>
            </div>

            <div className="flex justify-end space-x-4 mt-6">
              <button 
                onClick={() => setStep("upload")}
                className="bg-gray-500 text-white px-6 py-2 rounded hover:bg-gray-600"
              >
                Back
              </button>
              <button 
                onClick={processData}
                className="bg-green-600 text-white px-6 py-2 rounded hover:bg-green-700"
              >
                Process Data
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Step 3: Results */}
      {step === "results" && (
        <div className="space-y-6">
          <div className="bg-white p-6 rounded-lg border">
            <h3 className="text-xl font-semibold mb-4">Processed Data (First 5 rows)</h3>
            <div className="overflow-x-auto">
              <table className="w-full border">
                <thead>
                  <tr className="bg-gray-50">
                    {processedData[0] && Object.keys(processedData[0]).map(key => (
                      <th key={key} className="border p-2 text-left">{key}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {processedData.slice(0, 5).map((row, i) => (
                    <tr key={i}>
                      {Object.values(row).map((value: any, j) => (
                        <td key={j} className="border p-2">{value}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="flex justify-end space-x-4">
            <button 
              onClick={() => setStep("preprocess")}
              className="bg-gray-500 text-white px-6 py-2 rounded hover:bg-gray-600"
            >
              Back to Options
            </button>
            <button 
              onClick={downloadCSV}
              className="bg-blue-600 text-white px-6 py-2 rounded hover:bg-blue-700"
            >
              Download Processed CSV
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
