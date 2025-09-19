import { NextResponse } from 'next/server';
import Groq from 'groq';
import * as pdfParse from 'pdf-parse';

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY!,
});

async function extractTextFromPDF(file: Buffer): Promise<string> {
  try {
    const data = await pdfParse.default(file);
    return data.text;
  } catch (error) {
    console.error('Error extracting text from PDF:', error);
    throw new Error('Error al procesar el archivo PDF');
  }
}

const systemPrompt = `Eres un experto en análisis de currículos y recursos humanos. Tu tarea es analizar detalladamente el CV proporcionado y extraer información relevante en un formato estructurado.

Debes identificar y clasificar la información en las siguientes categorías:
1. Habilidades técnicas y blandas, indicando el nivel estimado (Básico, Intermedio, Avanzado)
2. Experiencia laboral, incluyendo posición, empresa y duración
3. Educación formal y certificaciones
4. Recomendar trabajos que coincidan con el perfil basándote en las habilidades y experiencia

La salida debe seguir EXACTAMENTE este formato JSON:
{
  "analysis": {
    "skills": [
      { "name": "string", "level": "string" }
    ],
    "experience": [
      { "position": "string", "company": "string", "duration": "string" }
    ],
    "education": [
      { "degree": "string", "institution": "string", "year": "string" }
    ]
  },
  "job_recommendations": [
    {
      "title": "string",
      "company": "string",
      "location": "string",
      "match_percentage": number
    }
  ]
}`;

const userPromptTemplate = (cvText: string) => `Analiza el siguiente CV y extrae la información siguiendo el formato especificado:

${cvText}

Asegúrate de:
1. Identificar todas las habilidades mencionadas y estimar su nivel
2. Extraer la experiencia laboral completa
3. Incluir toda la información educativa
4. Recomendar al menos 3 trabajos relevantes basados en el perfil
5. Asignar porcentajes de coincidencia realistas para cada trabajo recomendado

Responde ÚNICAMENTE con el JSON solicitado, sin texto adicional.`;

export async function POST(request: Request) {
  try {
    const formData = await request.formData();
    const file = formData.get('file') as File;

    if (!file) {
      return NextResponse.json(
        { error: 'No se ha proporcionado ningún archivo' },
        { status: 400 }
      );
    }

    // Convertir el archivo a Buffer y extraer el texto
    const buffer = Buffer.from(await file.arrayBuffer());
    const cvText = await extractTextFromPDF(buffer);

    // Analizar el CV usando Groq
    const completion = await groq.chat.completions.create({
      messages: [
        { role: 'system', content: systemPrompt },
        { role: 'user', content: userPromptTemplate(cvText) }
      ],
      model: 'mixtral-8x7b-32768',
      temperature: 0.3,
      max_tokens: 4000,
    });

    // Verificar que la respuesta tenga la estructura esperada
    if (!completion?.choices?.[0]?.message?.content) {
      throw new Error('Respuesta de Groq inválida');
    }

    // Parsear la respuesta JSON
    const analysisResult = JSON.parse(completion.choices[0].message.content);

    // Verificar que el resultado tenga la estructura esperada
    if (!analysisResult?.analysis || !analysisResult?.job_recommendations) {
      throw new Error('Formato de respuesta inválido');
    }

    return NextResponse.json(analysisResult, { status: 200 });
  } catch (error) {
    console.error('Error processing CV:', error);
    return NextResponse.json(
      { error: 'Error al procesar el CV' },
      { status: 500 }
    );
  }
} 