import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import { Header } from './components/layout/Header';
import { Footer } from './components/layout/Footer';

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});

export const metadata: Metadata = {
  title: "DeepMatch",
  description: "DeepMatch es una plataforma de análisis de currículum y recomendación de empleo.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="es" className={inter.variable}>
      <body>
        <div className="min-h-screen bg-gradient-to-b from-blue-50 to-white">
          <Header />
          {children}
          <Footer />
        </div>
      </body>
    </html>
  );
}

