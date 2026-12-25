import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { Playground } from "@/components/Playground";
import { Word } from "@/components/Word";
import { OPENING } from "@/lib/examples";
import styles from "./page.module.css";

const REPO = "https://github.com/Abdalla-Eldoumani/qala-lang";

export default async function Page() {
  const opening = (await readFile(join(process.cwd(), "public/examples", `${OPENING.file}.qala`), "utf8")).trimEnd();
  return (
    <>
      <header className={styles.band}>
        <div>
          <Word className={styles.word} />
          <div className={styles.about}>
            <h1>Qala</h1>
            <p>
              <span lang="ar" dir="rtl">قال</span> means “he said”. In this language a function can say what it does, and
              the compiler checks that it’s true.
            </p>
          </div>
          <nav aria-label="Qala">
            <a href={`${REPO}/blob/main/docs/language-guide.md`}>Guide</a>
            <a href={REPO}>Source</a>
            <a href="https://crates.io/crates/qala-cli">Install</a>
          </nav>
        </div>
      </header>
      <Playground opening={opening} />
      <footer className={styles.foot}>
        <p>Made by <a href="https://abdallaeldoumani.com">Abdalla Eldoumani</a>. The compiler is Rust, and it runs in this page.</p>
        <a href={REPO}>Source</a>
      </footer>
    </>
  );
}
