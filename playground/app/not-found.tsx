import type { Metadata } from "next";
import Link from "next/link";
import { Word } from "@/components/Word";
import styles from "./not-found.module.css";

export const metadata: Metadata = { title: "Qala: no such page" };

export default function NotFound() {
  return (
    <main className={styles.lost}>
      <Word className={styles.word} />
      <h1>There’s no page here.</h1>
      <p><Link href="/">Go to the playground</Link></p>
    </main>
  );
}
