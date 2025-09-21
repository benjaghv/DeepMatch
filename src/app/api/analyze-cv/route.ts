import { NextResponse } from 'next/server';
import Groq from 'groq';
import * as pdfParse from 'pdf-parse';

const groq = new Groq({
    apiKey: process.env.GROQ_API_KEY!,
});

async function extractTextFromPDF(file: Buffer): Promise<string> {
    try {
        console.log('📄 [EXTRACT] Iniciando extracción de texto del PDF...');
        const data = await pdfParse.default(file);
        console.log(`�� [EXTRACT] Texto extraído: ${data.text.length} caracteres`);
        return data.text;
    } catch (error) {
        console.error('❌ [EXTRACT] Error extracting text from PDF:', error);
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
    console.log('🚀 [START] POST /api/analyze-cv - Iniciando procesamiento');

    try {
        // 1. Verificar API key
        console.log('🔑 [CHECK] Verificando GROQ_API_KEY...');
        if (!process.env.GROQ_API_KEY) {
            console.error('❌ [ERROR] GROQ_API_KEY no está configurada');
            return NextResponse.json(
                { error: 'API key de Groq no configurada' },
                { status: 500 }
            );
        }
        console.log('✅ [CHECK] GROQ_API_KEY configurada');

        // 2. Procesar FormData
        console.log('📋 [FORM] Procesando FormData...');
        const formData = await request.formData();
        console.log('✅ [FORM] FormData procesado');

        // 3. Obtener archivo
        console.log('📁 [FILE] Obteniendo archivo...');
        const file = formData.get('file') as File;
        console.log('�� [FILE] Archivo recibido:', {
            name: file?.name || 'null',
            size: file?.size || 0,
            type: file?.type || 'null'
        });

        if (!file) {
            console.error('❌ [ERROR] No se proporcionó archivo');
            return NextResponse.json(
                { error: 'No se ha proporcionado ningún archivo' },
                { status: 400 }
            );
        }

        // 4. Validar tipo de archivo
        console.log('�� [VALIDATE] Validando tipo de archivo...');
        if (file.type !== 'application/pdf') {
            console.error('❌ [ERROR] Tipo de archivo incorrecto:', file.type);
            return NextResponse.json(
                { error: 'El archivo debe ser un PDF' },
                { status: 400 }
            );
        }
        console.log('✅ [VALIDATE] Archivo PDF válido');

        // 5. Convertir a Buffer
        console.log('🔄 [BUFFER] Convirtiendo archivo a Buffer...');
        const buffer = Buffer.from(await file.arrayBuffer());
        console.log(`�� [BUFFER] Buffer creado: ${buffer.length} bytes`);

        // 6. Extraer texto del PDF
        console.log('📄 [EXTRACT] Iniciando extracción de texto...');
        const cvText = await extractTextFromPDF(buffer);

        if (!cvText || cvText.trim().length === 0) {
            console.error('❌ [ERROR] No se pudo extraer texto del PDF');
            return NextResponse.json(
                { error: 'No se pudo extraer texto del PDF' },
                { status: 400 }
            );
        }
        console.log('✅ [EXTRACT] Texto extraído exitosamente');

        // 7. Enviar a Groq
        console.log('🤖 [GROQ] Enviando solicitud a Groq...');
        const completion = await groq.chat.completions.create({
            messages: [
                { role: 'system', content: systemPrompt },
                { role: 'user', content: userPromptTemplate(cvText) }
            ],
            model: 'llama-3.1-70b-versatile',
            temperature: 0.3,
            max_tokens: 4000,
        });
        console.log('✅ [GROQ] Respuesta de Groq recibida');

        // 8. Verificar respuesta de Groq
        console.log('🔍 [GROQ] Verificando respuesta...');
        if (!completion?.choices?.[0]?.message?.content) {
            console.error('❌ [ERROR] Respuesta de Groq inválida:', completion);
            throw new Error('Respuesta de Groq inválida');
        }
        console.log('✅ [GROQ] Respuesta válida');

        // 9. Parsear JSON
        console.log('🔄 [PARSE] Parseando respuesta JSON...');
        let analysisResult;
        try {
            const rawContent = completion.choices[0].message.content;
            console.log('📝 [PARSE] Contenido crudo (primeros 200 chars):', rawContent.substring(0, 200) + '...');

            analysisResult = JSON.parse(rawContent);
            console.log('✅ [PARSE] JSON parseado exitosamente');
        } catch (parseError) {
            console.error('❌ [ERROR] Error parsing JSON response:', parseError);
            console.error('📝 [ERROR] Raw response:', completion.choices[0].message.content);
            throw new Error('Error al procesar la respuesta del análisis');
        }

        // 10. Validar estructura
        console.log('�� [VALIDATE] Validando estructura de respuesta...');
        if (!analysisResult?.analysis || !analysisResult?.job_recommendations) {
            console.error('❌ [ERROR] Estructura de respuesta inválida:', analysisResult);
            throw new Error('Formato de respuesta inválido');
        }
        console.log('✅ [VALIDATE] Estructura válida');

        // 11. Éxito
        console.log('🎉 [SUCCESS] Análisis completado exitosamente');
        return NextResponse.json(analysisResult, { status: 200 });

    } catch (error) {
        console.error('❌ [FATAL] Error processing CV:', error);
        console.error('📊 [FATAL] Error details:', {
            name: error instanceof Error ? error.name : 'Unknown',
            message: error instanceof Error ? error.message : String(error),
            stack: error instanceof Error ? error.stack : undefined
        });

        return NextResponse.json(
            { error: error instanceof Error ? error.message : 'Error al procesar el CV' },
            { status: 500 }
        );
    }
}