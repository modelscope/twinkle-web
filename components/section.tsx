import type { Metadata } from 'next';
import { notFound } from 'next/navigation';
import { DocsBody, DocsDescription, DocsPage, DocsTitle } from 'fumadocs-ui/page';
import { createRelativeLink } from 'fumadocs-ui/mdx';
import { getMDXComponents } from '@/components/mdx';
import { sectionPage, sectionTree, type blogSource as BlogSource } from '@/lib/source';
import { editOptionsFromUrl } from '@/lib/edit-url';
import { findNeighbour } from 'fumadocs-core/page-tree';
import type { SectionKind } from './reading-layout';
import { plainToc } from '@/lib/toc';

// All section collections share the same defineDocs schema, so one concrete
// loader type describes them all (a bare ReturnType<typeof loader> loses it).
type Source = typeof BlogSource;
type Params = { lang: string; slug?: string[] };

// Shared renderer for the blog / webui / services sections: the docs reading
// layout without the version dimension. Sections have no index page: the nav and
// the sidebar title link to the first page of the section tree.
export async function SectionPage({ source, section, params }: {
  source: Source; section: Exclude<SectionKind, 'docs'>; params: Promise<Params>;
}) {
  const { lang, slug } = await params;
  const page = sectionPage(source, slug, lang);
  if (!page) notFound();
  const tree = sectionTree(source, lang);
  const MDX = page.data.body;
  const editUrl = (page.data as { editUrl?: string }).editUrl;

  return (
    <DocsPage className="swift-reading-page" toc={plainToc(page.data.toc)} full={page.data.full}
      editOnGithub={editOptionsFromUrl(editUrl)} footer={{ items: findNeighbour(tree, page.url) }}>
      <div className="swift-reading-meta"><span>{section.toUpperCase()}</span><span>SWIFT × TWINKLE</span></div>
      <DocsTitle>{page.data.title}</DocsTitle>
      <DocsDescription>{page.data.description}</DocsDescription>
      <DocsBody>
        <MDX components={getMDXComponents({ a: createRelativeLink(source, page) })} />
      </DocsBody>
    </DocsPage>
  );
}

export function sectionStaticParams(source: Source) {
  const all = source.generateParams('slug', 'locale').map((p) => ({ slug: p.slug, lang: p.locale }));
  // zh pages without an en translation are also exported under /en (see sectionPage).
  const en = new Set(all.filter((p) => p.lang === 'en').map((p) => (p.slug ?? []).join('/')));
  const zhOnly = all.filter((p) => p.lang === 'zh' && !en.has((p.slug ?? []).join('/')));
  return [...all, ...zhOnly.map((p) => ({ slug: p.slug, lang: 'en' }))];
}

export async function sectionMetadata(source: Source, params: Promise<Params>): Promise<Metadata> {
  const { lang, slug } = await params;
  const page = sectionPage(source, slug, lang);
  if (!page) return {};
  return { title: page.data.title, description: page.data.description };
}
