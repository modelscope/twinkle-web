import type { ReactNode } from 'react';
import { ReadingLayout } from '@/components/reading-layout';
import { blogSource, sectionTree } from '@/lib/source';

export default async function BlogLayout({ params, children }: {
  params: Promise<{ lang: string }>; children: ReactNode;
}) {
  const { lang } = await params;
  return <ReadingLayout section="blog" lang={lang} tree={sectionTree(blogSource, lang)}>{children}</ReadingLayout>;
}
