import { useState, useRef } from 'react';
import { Upload, FileCheck, AlertCircle, Brain, Activity, CheckCircle, XCircle, Download, Trash2, Clock } from 'lucide-react';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000';

interface PredictionResult {
  image_type: string;
  prediction: string;
  confidence: number;
  gradcam_image: string;
  explainability: string;
  routing_confidence: number;
}

interface AnalysisSession {
  id: string;
  file: File;
  previewUrl: string;
  result: PredictionResult;
  timestamp: Date;
}

function ResultCard({ session, onDelete }: { session: AnalysisSession; onDelete: (id: string) => void }) {
  const result = session.result;
  const isHighConfidence = result.confidence * 100 >= 80;
  const isMediumConfidence = result.confidence * 100 >= 60;

  return (
    <div className="bg-white rounded-2xl shadow-lg hover:shadow-2xl transition-all duration-300 border border-slate-100 overflow-hidden group">
      <div className="absolute top-0 left-0 right-0 h-1 bg-gradient-to-r from-blue-500 via-blue-600 to-blue-700"></div>

      <div className="p-6">
        <div className="flex items-start justify-between mb-5">
          <div className="flex items-center gap-2">
            <div className="p-2 rounded-lg bg-blue-50 group-hover:bg-blue-100 transition-colors">
              <Clock className="w-4 h-4 text-blue-600" />
            </div>
            <span className="text-xs text-slate-500">
              {session.timestamp.toLocaleTimeString()}
            </span>
          </div>
          <button
            onClick={() => onDelete(session.id)}
            className="p-2 rounded-lg hover:bg-red-50 transition-all duration-200"
            title="Delete this analysis"
          >
            <Trash2 className="w-4 h-4 text-slate-400 hover:text-red-500 transition-colors" />
          </button>
        </div>

        <div className="grid lg:grid-cols-2 gap-6">
          <div className="space-y-4">
            <div className="bg-gradient-to-br from-slate-50 to-slate-100 rounded-xl p-4 border border-slate-200">
              <h3 className="text-sm font-semibold text-slate-600 mb-3">ANALYSIS SUMMARY</h3>
              <div className="space-y-3">
                <div>
                  <p className="text-xs text-slate-500 uppercase tracking-wide mb-1">Image Type</p>
                  <p className="text-lg font-bold text-slate-800 capitalize">
                    {result.image_type}
                  </p>
                </div>
                <div className="pt-3 border-t border-slate-200">
                  <p className="text-xs text-slate-500 uppercase tracking-wide mb-1">Prediction</p>
                  <p className="text-xl font-bold bg-gradient-to-r from-blue-600 to-blue-700 bg-clip-text text-transparent capitalize">
                    {result.prediction}
                  </p>
                </div>
                <div className="pt-3 border-t border-slate-200">
                  <p className="text-xs text-slate-500 uppercase tracking-wide mb-2">Confidence Level</p>
                  <div className="flex items-center gap-3">
                    <div className="flex-1 bg-slate-200 rounded-full h-2.5 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-500 ${
                          isHighConfidence
                            ? 'bg-gradient-to-r from-green-400 to-green-600'
                            : isMediumConfidence
                            ? 'bg-gradient-to-r from-yellow-400 to-yellow-600'
                            : 'bg-gradient-to-r from-red-400 to-red-600'
                        }`}
                        style={{ width: `${result.confidence * 100}%` }}
                      ></div>
                    </div>
                    <span className="text-sm font-bold text-slate-800 whitespace-nowrap">
                      {(result.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {result.routing_confidence && (
              <div className="bg-gradient-to-br from-blue-50 to-blue-100 rounded-xl p-4 border border-blue-200">
                <p className="text-xs text-blue-600 uppercase tracking-wide mb-1">Routing Confidence</p>
                <p className="text-lg font-bold text-blue-700">
                  {(result.routing_confidence * 100).toFixed(1)}%
                </p>
              </div>
            )}
          </div>

          <div className="space-y-4">
            <div className="bg-gradient-to-br from-slate-50 to-slate-100 rounded-xl p-4 border border-slate-200 overflow-hidden group/image">
              <h3 className="text-sm font-semibold text-slate-600 mb-3">GRAD-CAM HEATMAP</h3>
              <div className="rounded-lg overflow-hidden shadow-md bg-white mb-3 group-hover/image:shadow-lg transition-shadow">
                <img
                  src={result.gradcam_image}
                  alt="Grad-CAM Visualization"
                  className="w-full h-auto"
                  onError={(e) => {
                    const target = e.target as HTMLImageElement;
                    target.src = session.previewUrl || '';
                  }}
                />
              </div>
              <button
                className="w-full bg-gradient-to-r from-blue-600 to-blue-700 hover:from-blue-700 hover:to-blue-800 text-white font-semibold px-4 py-2 rounded-lg transition-all duration-200 flex items-center justify-center gap-2 shadow-md hover:shadow-lg"
                onClick={() => {
                  const link = document.createElement('a');
                  link.href = result.gradcam_image;
                  link.download = `gradcam_${session.id}.png`;
                  document.body.appendChild(link);
                  link.click();
                  document.body.removeChild(link);
                }}
              >
                <Download className="w-4 h-4" />
                Download
              </button>
            </div>
          </div>
        </div>

        {typeof result.explainability === 'string' ? (
          <div className="mt-6 bg-gradient-to-r from-blue-50 to-cyan-50 rounded-xl p-5 border border-blue-100">
            <h3 className="text-sm font-semibold text-slate-800 mb-3 uppercase tracking-wide">AI Explainability</h3>
            <p className="text-slate-700 leading-relaxed text-sm">
              {result.explainability}
            </p>
          </div>
        ) : (
          <div className="mt-6 bg-gradient-to-r from-blue-50 to-cyan-50 rounded-xl p-5 border border-blue-100">
            <h3 className="text-sm font-semibold text-slate-800 mb-3 uppercase tracking-wide">AI Explainability</h3>
            <p className="text-slate-700 mb-4 leading-relaxed text-sm">
              {result.explainability?.cancer_explanation || result.explainability}
            </p>

            {typeof result.explainability === 'object' && (
              <div className="grid md:grid-cols-2 gap-4">
                {result.explainability?.common_symptoms?.length > 0 && (
                  <div>
                    <h4 className="font-semibold text-slate-800 mb-2 text-xs uppercase tracking-wide">Common Symptoms</h4>
                    <ul className="space-y-1">
                      {result.explainability.common_symptoms.map((s: string, i: number) => (
                        <li key={i} className="text-sm text-slate-600 flex items-start gap-2">
                          <span className="text-blue-600 mt-0.5">•</span>
                          {s}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.explainability?.risk_factors?.length > 0 && (
                  <div>
                    <h4 className="font-semibold text-slate-800 mb-2 text-xs uppercase tracking-wide">Risk Factors</h4>
                    <ul className="space-y-1">
                      {result.explainability.risk_factors.map((r: string, i: number) => (
                        <li key={i} className="text-sm text-slate-600 flex items-start gap-2">
                          <span className="text-blue-600 mt-0.5">•</span>
                          {r}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.explainability?.possible_causes?.length > 0 && (
                  <div>
                    <h4 className="font-semibold text-slate-800 mb-2 text-xs uppercase tracking-wide">Possible Causes</h4>
                    <ul className="space-y-1">
                      {result.explainability.possible_causes.map((s: string, i: number) => (
                        <li key={i} className="text-sm text-slate-600 flex items-start gap-2">
                          <span className="text-blue-600 mt-0.5">•</span>
                          {s}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.explainability?.preventive_measures?.length > 0 && (
                  <div>
                    <h4 className="font-semibold text-slate-800 mb-2 text-xs uppercase tracking-wide">Preventive Measures</h4>
                    <ul className="space-y-1">
                      {result.explainability.preventive_measures.map((s: string, i: number) => (
                        <li key={i} className="text-sm text-slate-600 flex items-start gap-2">
                          <span className="text-blue-600 mt-0.5">•</span>
                          {s}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.explainability?.recommended_next_steps?.length > 0 && (
                  <div>
                    <h4 className="font-semibold text-slate-800 mb-2 text-xs uppercase tracking-wide">Recommended Next Steps</h4>
                    <ul className="space-y-1">
                      {result.explainability.recommended_next_steps.map((s: string, i: number) => (
                        <li key={i} className="text-sm text-slate-600 flex items-start gap-2">
                          <span className="text-blue-600 mt-0.5">•</span>
                          {s}
                        </li>
                      ))}


                    </ul>
                  </div>
                )}
                
                {result.explainability?.imaging_characteristics?.length > 0 && (
                  <div>
                    <h4 className="font-semibold text-slate-800 mb-2 text-xs uppercase tracking-wide">Gradcam Characteristics</h4>
                    <ul className="space-y-1">
                      {result.explainability.imaging_characteristics.map((s: string, i: number) => (
                        <li key={i} className="text-sm text-slate-600 flex items-start gap-2">
                          <span className="text-blue-600 mt-0.5">•</span>
                          {s}
                        </li>
                      ))}


                    </ul>
                  </div>
                )}
              </div>
            )}
            
            <h3 className="text-sm font-semibold text-slate-800 mb-3 uppercase tracking-wide">When To Consult</h3>
            <p className="text-slate-700 mb-4 leading-relaxed text-sm">
              {result.explainability?.when_to_consult || result.explainability}
            </p>

            <p className="text-red-700 mb-4 leading-relaxed text-sm">
            <h3 className="text-sm font-semibold text-slate-800 mb-3 uppercase tracking-wide">Medical Desclaimer</h3>
              {result.explainability?.medical_disclaimer || result.explainability}
            </p><br></br>

          </div>
        )}
      </div>
    </div>
  );
}

function UploadSection({ onResultAdded, isLoading, previewUrl, selectedFile, onFileSelect, onSubmit }: any) {
  const [localDragging, setLocalDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setLocalDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setLocalDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setLocalDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) {
      onFileSelect(file);
    }
  };

  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onFileSelect(file);
    }
  };

  const clearSelection = () => {
    onFileSelect(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="bg-gradient-to-br from-white to-slate-50 rounded-2xl shadow-lg border border-slate-100 p-8 hover:shadow-xl transition-shadow duration-300">
      <div className="flex items-center gap-3 mb-6">
        <div className="p-2.5 rounded-lg bg-blue-100">
          <Upload className="w-5 h-5 text-blue-600" />
        </div>
        <h2 className="text-2xl font-bold text-slate-800">Upload Medical Image</h2>
      </div>

      <div
        className={`border-3 border-dashed rounded-2xl p-12 text-center transition-all duration-300 ${
          localDragging
            ? 'border-blue-500 bg-blue-50 scale-105'
            : 'border-slate-300 bg-slate-50 hover:border-blue-400 hover:bg-blue-50'
        }`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          onChange={handleFileInputChange}
          className="hidden"
          id="file-input"
        />

        {!previewUrl ? (
          <div>
            <div className="mb-4">
              <Upload className="w-16 h-16 text-slate-300 mx-auto mb-4 group-hover:text-blue-400 transition-colors" />
            </div>
            <p className="text-lg font-semibold text-slate-700 mb-2">
              Drag and drop your medical image here
            </p>
            <p className="text-sm text-slate-500 mb-6">Supported formats: PNG, JPG, JPEG, GIF, WebP</p>
            <label htmlFor="file-input">
              <span className="inline-block bg-gradient-to-r from-blue-600 to-blue-700 hover:from-blue-700 hover:to-blue-800 text-white font-semibold px-8 py-3 rounded-lg cursor-pointer transition-all duration-200 shadow-md hover:shadow-lg transform hover:scale-105">
                Browse Files
              </span>
            </label>
          </div>
        ) : (
          <div>
            <div className="max-w-xs mx-auto mb-6">
              <div className="rounded-xl shadow-lg overflow-hidden border-2 border-blue-200 hover:border-blue-400 transition-colors">
                <img
                  src={previewUrl}
                  alt="Preview"
                  className="w-full h-auto"
                />
              </div>
            </div>
            <div className="flex items-center justify-center gap-2 text-green-600 mb-6">
              <FileCheck className="w-5 h-5" />
              <span className="font-semibold">{selectedFile?.name}</span>
            </div>
            <div className="flex gap-3 justify-center flex-wrap">
              <button
                onClick={onSubmit}
                disabled={isLoading}
                className="bg-gradient-to-r from-blue-600 to-blue-700 hover:from-blue-700 hover:to-blue-800 disabled:from-slate-400 disabled:to-slate-500 text-white font-semibold px-8 py-3 rounded-lg transition-all duration-200 shadow-md hover:shadow-lg disabled:cursor-not-allowed transform hover:scale-105 flex items-center gap-2"
              >
                {isLoading ? (
                  <>
                    <span className="animate-spin rounded-full h-4 w-4 border-2 border-white border-t-transparent"></span>
                    Analyzing...
                  </>
                ) : (
                  'Analyze Image'
                )}
              </button>
              <button
                onClick={clearSelection}
                disabled={isLoading}
                className="bg-slate-200 hover:bg-slate-300 disabled:bg-slate-100 text-slate-700 font-semibold px-6 py-3 rounded-lg transition-all duration-200 disabled:cursor-not-allowed transform hover:scale-105"
              >
                Clear
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sessions, setSessions] = useState<AnalysisSession[]>([]);

  const handleFileSelect = (file: File | null) => {
    if (!file) {
      setSelectedFile(null);
      setPreviewUrl(null);
      setError(null);
      return;
    }

    if (file && file.type.startsWith('image/')) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setError(null);
    } else {
      setError('Please select a valid image file');
      setSelectedFile(null);
      setPreviewUrl(null);
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      setError('Please select an image first');
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('image', selectedFile);

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || 'Backend error while predicting');
      }

      const data: PredictionResult = await response.json();

      const newSession: AnalysisSession = {
        id: Date.now().toString(),
        file: selectedFile,
        previewUrl: previewUrl!,
        result: data,
        timestamp: new Date(),
      };

      setSessions([newSession, ...sessions]);
      handleFileSelect(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred during prediction');
    } finally {
      setIsLoading(false);
    }
  };

  const handleDeleteSession = (id: string) => {
    setSessions(sessions.filter(session => session.id !== id));
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-blue-900 to-slate-900">
      <div className="absolute inset-0 overflow-hidden pointer-events-none">
        <div className="absolute top-0 right-0 w-96 h-96 bg-blue-500/10 rounded-full blur-3xl"></div>
        <div className="absolute bottom-0 left-0 w-96 h-96 bg-blue-600/10 rounded-full blur-3xl"></div>
      </div>

      <div className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
        <header className="text-center mb-16">
          <div className="flex items-center justify-center gap-4 mb-6">
            <div className="p-4 rounded-2xl bg-gradient-to-br from-blue-600 to-blue-700 shadow-2xl hover:shadow-blue-500/50 transition-shadow duration-300">
              <Brain className="w-10 h-10 text-white" />
            </div>
            <h1 className="text-5xl font-bold text-white drop-shadow-lg">
              MedAI <span className="bg-gradient-to-r from-blue-400 to-cyan-400 bg-clip-text text-transparent">Diagnostics</span>
            </h1>
          </div>
          <p className="text-lg text-slate-200 max-w-3xl mx-auto leading-relaxed drop-shadow">
            Advanced AI-powered medical image analysis for brain tumor and breast cancer detection
            with explainable Grad-CAM visualization technology
          </p>
        </header>

        <div className="bg-white/95 backdrop-blur-xl rounded-3xl shadow-2xl p-10 mb-12 border border-white/20">
          <h2 className="text-3xl font-bold text-slate-800 mb-8 flex items-center gap-3">
            <div className="p-3 rounded-lg bg-blue-100">
              <Activity className="w-7 h-7 text-blue-600" />
            </div>
            Supported Detection Models
          </h2>
          <div className="grid md:grid-cols-2 gap-8">
            <div className="bg-gradient-to-br from-blue-50 to-blue-100 rounded-2xl p-8 border border-blue-200 hover:shadow-lg hover:border-blue-400 transition-all duration-300 transform hover:scale-105">
              <h3 className="text-2xl font-bold text-blue-900 mb-6">Brain Tumor Detection</h3>
              <ul className="space-y-3">
                {['Glioma', 'Meningioma', 'Pituitary Tumor', 'No Tumor'].map((item, i) => (
                  <li key={i} className="flex items-center gap-3">
                    <CheckCircle className="w-5 h-5 text-blue-600 flex-shrink-0" />
                    <span className="text-slate-700 font-medium">{item}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="bg-gradient-to-br from-green-50 to-green-100 rounded-2xl p-8 border border-green-200 hover:shadow-lg hover:border-green-400 transition-all duration-300 transform hover:scale-105">
              <h3 className="text-2xl font-bold text-green-900 mb-6">Breast Cancer Detection</h3>
              <ul className="space-y-3">
                {['Benign', 'Malignant', 'Normal'].map((item, i) => (
                  <li key={i} className="flex items-center gap-3">
                    <CheckCircle className="w-5 h-5 text-green-600 flex-shrink-0" />
                    <span className="text-slate-700 font-medium">{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>

        <div className="mb-12">
          <UploadSection
            onResultAdded={() => {}}
            isLoading={isLoading}
            previewUrl={previewUrl}
            selectedFile={selectedFile}
            onFileSelect={handleFileSelect}
            onSubmit={handleSubmit}
          />

          {error && (
            <div className="mt-6 bg-red-500/10 backdrop-blur-xl border border-red-500/30 rounded-2xl p-6 flex items-start gap-4 animate-pulse">
              <XCircle className="w-6 h-6 text-red-400 mt-0.5 flex-shrink-0" />
              <div>
                <p className="text-red-100 font-semibold mb-1">Error</p>
                <p className="text-red-50">{error}</p>
              </div>
            </div>
          )}
        </div>

        {sessions.length > 0 && (
          <div className="mb-12">
            <div className="flex items-center gap-3 mb-8">
              <div className="p-3 rounded-lg bg-blue-600/20 border border-blue-400/50">
                <Clock className="w-6 h-6 text-blue-300" />
              </div>
              <h2 className="text-3xl font-bold text-white drop-shadow">Analysis History</h2>
              <span className="ml-auto bg-blue-600 text-white px-4 py-2 rounded-full font-bold shadow-lg">
                {sessions.length} {sessions.length === 1 ? 'Result' : 'Results'}
              </span>
            </div>

            <div className="grid gap-8">
              {sessions.map((session) => (
                <div key={session.id} className="animate-in fade-in slide-in-from-top-4 duration-500">
                  <ResultCard session={session} onDelete={handleDeleteSession} />
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="bg-gradient-to-r from-yellow-500/20 to-orange-500/20 backdrop-blur-xl border border-yellow-400/30 rounded-2xl p-8 mb-8">
          <div className="flex items-start gap-4">
            <AlertCircle className="w-7 h-7 text-yellow-300 mt-0.5 flex-shrink-0" />
            <div>
              <h3 className="text-xl font-bold text-yellow-100 mb-3">Medical Disclaimer</h3>
              <p className="text-yellow-50 leading-relaxed">
                This AI system is designed for research and educational purposes only. It does not provide medical diagnosis, treatment recommendations, or replace professional medical advice. All results should be reviewed and validated by qualified healthcare professionals. Please consult with a licensed physician for any medical concerns or decisions regarding patient care.
              </p>
            </div>
          </div>
        </div>

        <footer className="text-center text-slate-300 text-sm pb-8">
          <p>MedAI Diagnostics - Advanced Medical Image Analysis Platform</p>
          <p className="text-xs text-slate-400 mt-2">Session-based analysis • No data stored • Premium AI Technology</p>
        </footer>
      </div>
    </div>
  );
}

export default App;
