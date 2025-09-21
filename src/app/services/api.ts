const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3000";

export const analyzeCV = async (file: File): Promise<AnalysisResult> => {
  console.log('📁 [API] Archivo recibido:', {
    name: file.name,
    size: file.size,
    type: file.type
  });

  const formData = new FormData();
  formData.append('file', file);

  const url = `${API_URL}/api/analyze-cv`;
  console.log('🚀 [API] Enviando solicitud a:', url);

  const response = await fetch(url, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    throw new Error(errorData.error || `Error al procesar el CV: ${response.status} ${response.statusText}`);
  }

  return await response.json();
};
