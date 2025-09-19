import { NextRequest } from 'next/server';
import { POST } from '@/app/api/analyze-cv/route';
import * as pdfParse from 'pdf-parse';
import Groq from 'groq';
import { mockGroqCreate } from '../config/setup';

describe('CV Analysis API', () => {
  const mockPDFContent = 'Mock CV content with experience and skills';
  const mockAnalysisResponse = {
    analysis: {
      skills: [{ name: 'JavaScript', level: 'Avanzado' }],
      experience: [{ position: 'Developer', company: 'Test Corp', duration: '2 años' }],
      education: [{ degree: 'Computer Science', institution: 'Test University', year: '2022' }]
    },
    job_recommendations: [
      {
        title: 'Senior Developer',
        company: 'Tech Corp',
        location: 'Remote',
        match_percentage: 95
      }
    ]
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockGroqCreate.mockResolvedValue({
      choices: [
        {
          message: {
            role: 'assistant',
            content: JSON.stringify(mockAnalysisResponse)
          }
        }
      ]
    });
  });

  it('should handle PDF upload and return analysis', async () => {
    const formData = new FormData();
    const file = new File(['test pdf content'], 'test.pdf', { type: 'application/pdf' });
    formData.append('file', file);

    const request = new NextRequest('http://localhost:3000/api/analyze-cv', {
      method: 'POST',
      body: formData
    });

    const response = await POST(request);
    const result = await response.json();

    expect(response.status).toBe(200);
    expect(result).toEqual(mockAnalysisResponse);
    expect(pdfParse.default).toHaveBeenCalled();
    expect(mockGroqCreate).toHaveBeenCalled();
  });

  it('should handle missing file error', async () => {
    const formData = new FormData();
    const request = new NextRequest('http://localhost:3000/api/analyze-cv', {
      method: 'POST',
      body: formData
    });

    const response = await POST(request);
    const result = await response.json();

    expect(response.status).toBe(400);
    expect(result).toHaveProperty('error', 'No se ha proporcionado ningún archivo');
  });

  it('should handle PDF parsing error', async () => {
    (pdfParse.default as jest.Mock).mockRejectedValue(new Error('PDF parsing error'));

    const formData = new FormData();
    const file = new File(['invalid pdf'], 'test.pdf', { type: 'application/pdf' });
    formData.append('file', file);

    const request = new NextRequest('http://localhost:3000/api/analyze-cv', {
      method: 'POST',
      body: formData
    });

    const response = await POST(request);
    const result = await response.json();

    expect(response.status).toBe(500);
    expect(result).toHaveProperty('error', 'Error al procesar el CV');
  });

  it('should handle Groq API error', async () => {
    mockGroqCreate.mockRejectedValue(new Error('API error'));

    const formData = new FormData();
    const file = new File(['test pdf content'], 'test.pdf', { type: 'application/pdf' });
    formData.append('file', file);

    const request = new NextRequest('http://localhost:3000/api/analyze-cv', {
      method: 'POST',
      body: formData
    });

    const response = await POST(request);
    const result = await response.json();

    expect(response.status).toBe(500);
    expect(result).toHaveProperty('error', 'Error al procesar el CV');
  });
}); 