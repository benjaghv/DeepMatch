'use client';

import { useState, useCallback } from 'react';

interface CVUploaderProps {
  onFileSelect: (file: File) => void;
  isLoading?: boolean;
}

export const CVUploader = ({ onFileSelect, isLoading = false }: CVUploaderProps) => {
  const [isDragging, setIsDragging] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [isFileLoading, setIsFileLoading] = useState(false);

  const handleDragOver = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleFileChange = useCallback(async (selectedFile: File) => {
    setIsFileLoading(true);
    setFile(null);
    
    // Simular un pequeño delay para mostrar la animación
    await new Promise(resolve => setTimeout(resolve, 800));
    
    setFile(selectedFile);
    setIsFileLoading(false);
    onFileSelect(selectedFile);
  }, [onFileSelect]);

  const handleDrop = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) {
      handleFileChange(droppedFile);
    }
  }, [handleFileChange]);

  const handleFileSelect = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile) {
      handleFileChange(selectedFile);
    }
  }, [handleFileChange]);

  return (
    <div 
      className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all ${
        isDragging ? 'border-blue-500 bg-blue-50' : 'border-gray-300 hover:border-blue-400'
      } mb-8`}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      onClick={() => document.getElementById('cv-upload')?.click()}
    >
      <div className="space-y-4">
        <div className="bg-blue-100 p-4 rounded-full inline-block">
          {isLoading || isFileLoading ? (
            <svg className="w-10 h-10 text-blue-600 mx-auto animate-spin" fill="none" viewBox="0 0 24 24">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
            </svg>
          ) : (
            <svg className="w-10 h-10 text-blue-600 mx-auto" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
            </svg>
          )}
        </div>
        <h3 className="text-xl font-semibold">
          {isLoading || isFileLoading ? 'Procesando...' : file ? file.name : 'Arrastra tu CV aquí'}
        </h3>
        <p className="text-gray-500">
          O haz clic para seleccionar un archivo (PDF)
        </p>
        <input
          type="file"
          id="cv-upload"
          className="hidden"
          accept=".pdf"
          onChange={handleFileSelect}
        />
        <div className="pt-2">
          <span className="inline-block px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition-colors">
            {file ? 'Cambiar archivo' : 'Seleccionar archivo'}
          </span>
        </div>
      </div>
    </div>
  );
};