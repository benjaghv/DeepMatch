'use client';

import { useState } from 'react';
import { CVUploader } from './components/layout/cv/CVUploader';
import { CVAnalysis } from './components/layout/cv/CVAnalysis';
import { JobRecommendations } from './components/layout/cv/JobRecommendations';
import { analyzeCV } from './services/api';
import { AnalysisResult } from './types';

export default function Home() {
  const [isLoading, setIsLoading] = useState(false);
  const [analysisResult, setAnalysisResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFileSelect = async (file: File) => {
    setIsLoading(true);
    setError(null);

    try {
      const result = await analyzeCV(file);
      setAnalysisResult(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Ocurrió un error inesperado');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="container mx-auto px-4 py-12">
      <div className="text-center max-w-3xl mx-auto">
        <h1 className="text-4xl md:text-5xl font-bold text-gray-900 mb-6">
          Potencia tu búsqueda laboral con <span className="text-blue-600">IA</span>
        </h1>
        <p className="text-xl text-gray-600 mb-12">
          Sube tu CV y encuentra las mejores oportunidades laborales adaptadas a tu perfil profesional.
        </p>

        <CVUploader onFileSelect={handleFileSelect} isLoading={isLoading} />

        {error && (
          <div className="mt-6 p-4 bg-red-50 text-red-700 rounded-lg">
            {error}
          </div>
        )}

        {analysisResult && (
          <div className="mt-8 grid grid-cols-1 md:grid-cols-12 gap-8">
            <CVAnalysis analysis={analysisResult.analysis} />
            <JobRecommendations jobs={analysisResult.job_recommendations} />
          </div>
        )}
      </div>
    </main>
  );
}