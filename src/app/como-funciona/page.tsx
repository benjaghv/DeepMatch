import React from 'react';
import Link from 'next/link';

export default function ComoFunciona() {
  return (
    <main className="container mx-auto px-4 py-12">
      <div className="max-w-4xl mx-auto">
        <h1 className="text-4xl font-bold text-gray-900 mb-8 text-center">
          ¿Cómo funciona DeepMatch?
        </h1>

        <div className="space-y-12">
          {/* Sección 1: Análisis de CV */}
          <section className="bg-white rounded-xl p-8 shadow-sm border border-gray-100">
            <div className="flex items-start gap-6">
              <div className="bg-blue-100 p-4 rounded-full">
                <svg className="w-8 h-8 text-blue-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                </svg>
              </div>
              <div>
                <h2 className="text-2xl font-semibold text-gray-900 mb-4">1. Análisis de CV</h2>
                <p className="text-gray-600 leading-relaxed">
                  Nuestro sistema de IA analiza tu CV para extraer información clave como habilidades, 
                  experiencia laboral, educación y roles anteriores. Utilizamos tecnología avanzada 
                  para comprender tu perfil profesional de manera precisa.
                </p>
              </div>
            </div>
          </section>

          {/* Sección 2: Búsqueda Inteligente */}
          <section className="bg-white rounded-xl p-8 shadow-sm border border-gray-100">
            <div className="flex items-start gap-6">
              <div className="bg-green-100 p-4 rounded-full">
                <svg className="w-8 h-8 text-green-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                </svg>
              </div>
              <div>
                <h2 className="text-2xl font-semibold text-gray-900 mb-4">2. Búsqueda Inteligente</h2>
                <p className="text-gray-600 leading-relaxed">
                  Basándonos en tu perfil, buscamos oportunidades laborales que coincidan con tus 
                  habilidades y experiencia. Utilizamos múltiples estrategias de búsqueda para 
                  encontrar las ofertas más relevantes en tiempo real.
                </p>
              </div>
            </div>
          </section>

          {/* Sección 3: Recomendaciones Personalizadas */}
          <section className="bg-white rounded-xl p-8 shadow-sm border border-gray-100">
            <div className="flex items-start gap-6">
              <div className="bg-purple-100 p-4 rounded-full">
                <svg className="w-8 h-8 text-purple-600" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                </svg>
              </div>
              <div>
                <h2 className="text-2xl font-semibold text-gray-900 mb-4">3. Recomendaciones Personalizadas</h2>
                <p className="text-gray-600 leading-relaxed">
                  Presentamos las ofertas de trabajo más relevantes, incluyendo detalles como salario, 
                  tipo de trabajo y ubicación. Cada recomendación está personalizada según tu perfil 
                  profesional específico.
                </p>
              </div>
            </div>
          </section>
        </div>

        <div className="mt-12 text-center">
          <Link 
            href="/"
            className="inline-flex items-center justify-center px-6 py-3 border border-transparent text-base font-medium rounded-md text-white bg-blue-600 hover:bg-blue-700 transition-colors"
          >
            Comienza ahora
          </Link>
        </div>
      </div>
    </main>
  );
}
