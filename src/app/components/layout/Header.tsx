import Link from 'next/link';

export const Header = () => {
  return (
    <header className="bg-white shadow-sm sticky top-0 z-10">
      <div className="container mx-auto px-4 py-4">
        <div className="flex justify-between items-center">
          <Link href="/" className="text-2xl font-bold text-blue-600">
            DeepMatch
          </Link>
          <nav className="hidden md:block">
            <ul className="flex space-x-6">
              <li><Link href="/" className="text-gray-600 hover:text-blue-600 transition-colors">Inicio</Link></li>
              <li><Link href="/como-funciona" className="text-gray-600 hover:text-blue-600 transition-colors">Cómo funciona</Link></li>
            </ul>
          </nav>
        </div>
      </div>
    </header>
  );
};