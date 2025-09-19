export const Footer = () => {
    return (
      <footer className="bg-white border-t border-gray-200 mt-16">
        <div className="container mx-auto px-4 py-8">
          <div className="flex flex-col md:flex-row justify-between items-center">
            <p className="text-gray-500 text-sm">
              &copy; {new Date().getFullYear()} DeepMatch. Todos los derechos reservados.
            </p>
          </div>
        </div>
      </footer>
    );
  };