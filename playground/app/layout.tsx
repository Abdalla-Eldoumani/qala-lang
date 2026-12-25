import type { Metadata, Viewport } from "next";
import "@fontsource/aref-ruqaa/400.css";
import "@fontsource/alegreya-sans/400.css";
import "@fontsource/alegreya-sans/500.css";
import "@fontsource/alegreya-sans/700.css";
import "@fontsource-variable/inconsolata/standard.css";
import "./globals.css";

const URL_ = "https://qala-lang.vercel.app";
const DESCRIPTION = "A small language where a function can say what it does, and the compiler checks that it’s true. Try it in the browser.";

export const metadata: Metadata = {
  metadataBase: new URL(URL_),
  title: "Qala",
  description: DESCRIPTION,
  alternates: { canonical: "/" },
  openGraph: { type: "website", siteName: "Qala", url: URL_, title: "Qala", description: DESCRIPTION },
  twitter: { card: "summary_large_image", title: "Qala", description: DESCRIPTION },
};

export const viewport: Viewport = { themeColor: "#0e4a3c", width: "device-width", initialScale: 1 };

const software = {
  "@context": "https://schema.org",
  "@type": "SoftwareSourceCode",
  name: "Qala",
  description: DESCRIPTION,
  url: URL_,
  codeRepository: "https://github.com/Abdalla-Eldoumani/qala-lang",
  programmingLanguage: "Rust",
  license: "https://opensource.org/licenses/MIT",
  author: { "@type": "Person", name: "Abdalla Eldoumani", url: "https://abdallaeldoumani.com" },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <script type="application/ld+json">{JSON.stringify(software)}</script>
        {children}
      </body>
    </html>
  );
}
