<script lang="ts">
  import ActionMenuItem from '#lib/components/ActionMenuItem.svelte';
  import OnEvents from '#lib/components/OnEvents.svelte';
  import ControlAppBar from '#lib/components/shared-components/ControlAppBar.svelte';
  import ButtonContextMenu from '#lib/components/shared-components/context-menu/ButtonContextMenu.svelte';
  import GalleryViewer from '#lib/components/shared-components/gallery-viewer/GalleryViewer.svelte';
  import AssetSelectControlBar from '#lib/components/timeline/AssetSelectControlBar.svelte';
  import ChangeDate from '#lib/components/timeline/actions/ChangeDateAction.svelte';
  import ChangeDescription from '#lib/components/timeline/actions/ChangeDescriptionAction.svelte';
  import ChangeLocation from '#lib/components/timeline/actions/ChangeLocationAction.svelte';
  import DeleteAssets from '#lib/components/timeline/actions/DeleteAssetsAction.svelte';
  import DownloadAction from '#lib/components/timeline/actions/DownloadAction.svelte';
  import FavoriteAction from '#lib/components/timeline/actions/FavoriteAction.svelte';
  import SetVisibilityAction from '#lib/components/timeline/actions/SetVisibilityAction.svelte';
  import { assetMultiSelectManager } from '#lib/managers/asset-multi-select-manager.svelte.ts';
  import { searchManager } from '#lib/managers/search-manager.svelte.ts';
  import type { TimelineAsset, Viewport } from '#lib/managers/timeline-manager/types.ts';
  import RatingsFilters from '#lib/rater/RatingsFilters.svelte';
  import { searchByScore, type RaterSearch } from '#lib/rater/api.ts';
  import { loadForm, saveForm, toSearch } from '#lib/rater/search.ts';
  import { Route } from '#lib/route.ts';
  import { getAssetBulkActions } from '#lib/services/asset.service.ts';
  import { handleError } from '#lib/utils/handle-error.ts';
  import { toTimelineAsset } from '#lib/utils/timeline-util.ts';
  import { getAllAlbums, type AlbumResponseDto, type AssetResponseDto } from '@immich/sdk';
  import {
    ActionButton,
    Button,
    CommandPaletteDefaultProvider,
    Icon,
    IconButton,
    LoadingSpinner,
    Text,
  } from '@immich/ui';
  import { mdiArrowLeft, mdiDotsVertical, mdiFilterVariant, mdiImageOffOutline, mdiSelectAll } from '@mdi/js';
  import { onDestroy, onMount, tick } from 'svelte';
  import { t } from 'svelte-i18n';
  import { afterNavigate, goto } from '$app/navigation';
  import { page } from '$app/state';
  import type { PageProps } from './$types';

  const PAGE_SIZE = 250;

  let { data }: PageProps = $props();

  let form = $state(loadForm(data.metrics));
  let albums = $state<AlbumResponseDto[]>([]);
  let showFilters = $state(false);

  const viewport: Viewport = $state({ width: 0, height: 0 });
  let resultsElement: HTMLElement | undefined = $state();

  let assets = $state<AssetResponseDto[]>([]);
  let total = $state<number>();
  let nextOffset = $state<number | null>(null);
  let loadedCount = $state(0);
  // GalleryViewer and the photo viewer also take photos out of the list themselves, so count instead of tracking calls.
  // Each one missing here has left the server's results as well, which moves the rest forward.
  const removedCount = $derived(loadedCount - assets.length);
  let isLoading = $state(true);
  let controller: AbortController | undefined;

  // GalleryViewer adds its own history entries, so history.back() would not leave this page
  let previousRoute = $state<string>(Route.photos());
  let scrollY = $state(0);
  let lastScrollY = 0;

  // as text, so that edits which do not change the search do not start one
  const searchJson = $derived(JSON.stringify(toSearch(searchManager.filter, form)));

  $effect(() => {
    // the page is hidden while a photo is open, which resets the scroll position
    if (scrollY) {
      lastScrollY = scrollY;
    }
  });

  afterNavigate(({ from }) => {
    if (from?.url && from.route.id !== page.route.id) {
      previousRoute = from.url.href;
    }
    void tick().then(() => window.scrollTo(0, lastScrollY));
  });

  onMount(async () => {
    try {
      albums = await getAllAlbums({});
    } catch (error) {
      handleError(error, 'Could not load the albums');
    }
  });

  // Immich's filter sections share one form with the search bar: start and leave it empty
  searchManager.reset();
  onDestroy(() => {
    controller?.abort();
    searchManager.reset();
  });

  $effect(() => saveForm($state.snapshot(form)));

  $effect(() => {
    const search = JSON.parse(searchJson) as RaterSearch;
    const timer = setTimeout(() => void load(search, 0), 300);
    return () => clearTimeout(timer);
  });

  const load = async (search: RaterSearch, offset: number) => {
    controller?.abort();
    const current = (controller = new AbortController());
    isLoading = true;
    const removedBefore = removedCount;
    try {
      const result = await searchByScore(search, { offset, size: PAGE_SIZE }, current.signal);
      if (offset === 0) {
        assetMultiSelectManager.clear();
        assets = result.items;
        total = result.total ?? undefined;
        nextOffset = result.nextOffset;
        lastScrollY = 0;
        window.scrollTo(0, 0);
      } else {
        // photos removed during the request may or may not have been in this page: overlap rather than skip some
        nextOffset = result.nextOffset === null ? null : result.nextOffset - (removedCount - removedBefore);
        total = total === undefined ? undefined : total - removedCount;
        const known = new Set(assets.map(({ id }) => id));
        assets.push(...result.items.filter(({ id }) => !known.has(id)));
      }
      loadedCount = assets.length;
    } catch (error) {
      if (!current.signal.aborted) {
        nextOffset = null;
        handleError(error, $t('loading_search_results_failed'));
      }
    } finally {
      if (controller === current) {
        isLoading = false;
      }
    }
  };

  const reload = () => void load(JSON.parse(searchJson) as RaterSearch, 0);

  const loadNextPage = () => {
    if (nextOffset !== null && !isLoading) {
      void load(JSON.parse(searchJson) as RaterSearch, Math.max(0, nextOffset - removedCount));
    }
  };

  const removeAssets = (ids: string[]) => {
    const removed = new Set(ids);
    assets = assets.filter(({ id }) => !removed.has(id));
  };

  const onAlbumAddAssets = ({ assetIds }: { assetIds: string[] }) => {
    assetMultiSelectManager.clear();
    if (searchManager.filter.display.isNotInAlbum) {
      removeAssets(assetIds);
    }
  };

  const onAssetsArchive = (ids: string[]) => {
    if (!searchManager.filter.display.isArchive) {
      removeAssets(ids);
    }
  };

  const onAssetsUnarchive = (unarchived: TimelineAsset[]) => {
    if (searchManager.filter.display.isArchive) {
      removeAssets(unarchived.map(({ id }) => id));
    }
  };

  const onVisibilitySet = (ids: string[]) => {
    assetMultiSelectManager.clear();
    removeAssets(ids);
  };

  const onFavorite = (ids: string[], isFavorite: boolean) => {
    const changed = new Set(ids);
    for (const asset of assets) {
      if (changed.has(asset.id)) {
        asset.isFavorite = isFavorite;
      }
    }
  };
</script>

<svelte:window bind:scrollY bind:innerHeight={viewport.height} />
<OnEvents {onAlbumAddAssets} {onAssetsArchive} {onAssetsUnarchive} />

<div class="mx-4 mt-22 mb-12 lg:flex lg:items-start lg:gap-6">
  {#if data.metrics.length === 0}
    <div class="mx-auto max-w-xl py-24 text-center">
      <p class="text-2xl font-medium">No scores yet</p>
      <p class="mt-4">
        Open takeout-rater, go to its Scoring page and use “Send scores to Immich”. Photos with a score then show up
        here.
      </p>
    </div>
  {:else}
    <div class="lg:hidden">
      <Button
        size="small"
        variant="outline"
        color="secondary"
        leadingIcon={mdiFilterVariant}
        aria-expanded={showFilters}
        onclick={() => (showFilters = !showFilters)}>{showFilters ? 'Hide filters' : 'Filters and sorting'}</Button
      >
    </div>
    <aside
      class="{showFilters
        ? 'block'
        : 'hidden'} px-1 py-4 lg:sticky lg:top-22 lg:block lg:h-[calc(100dvh-(--spacing(22)))] lg:w-88 lg:shrink-0 lg:immich-scrollbar lg:overflow-y-auto lg:py-0 lg:pe-3 lg:pb-6"
      aria-label="Filters and sorting"
    >
      <RatingsFilters metrics={data.metrics} {albums} bind:form />
    </aside>

    <section class="relative min-w-0 flex-1" bind:clientWidth={viewport.width} bind:this={resultsElement}>
      <div class="flex h-8 items-center gap-3" aria-live="polite">
        {#if total !== undefined}
          <Text size="small" color="muted" data-testid="rater-total">
            {$t('items_count', { values: { count: total - removedCount } })}
          </Text>
        {/if}
        {#if isLoading && assets.length > 0}
          <LoadingSpinner size="small" />
        {/if}
      </div>

      {#if assets.length > 0}
        <GalleryViewer
          bind:assets
          assetInteraction={assetMultiSelectManager}
          onEndReached={loadNextPage}
          showArchiveIcon
          {viewport}
          onReload={reload}
          slidingWindowOffset={resultsElement?.offsetTop ?? 0}
        />
      {:else if isLoading}
        <div class="flex justify-center py-16"><LoadingSpinner size="giant" /></div>
      {:else}
        <div class="flex flex-col items-center py-24 text-center">
          <Icon icon={mdiImageOffOutline} size="3.5em" />
          <p class="mt-5 text-3xl font-medium">{$t('no_results')}</p>
          <p>Widen a score range or remove a filter.</p>
        </div>
      {/if}
    </section>
  {/if}
</div>

<div class="fixed inset-s-0 top-0 z-2 w-full">
  {#if assetMultiSelectManager.selectionActive}
    <AssetSelectControlBar>
      {const Actions = $derived(getAssetBulkActions($t))}
      <CommandPaletteDefaultProvider name={$t('assets')} actions={Object.values(Actions)} />

      <ActionButton action={Actions.CreateSharedLink} />
      <IconButton
        shape="round"
        color="secondary"
        variant="ghost"
        aria-label={$t('select_all')}
        icon={mdiSelectAll}
        onclick={() => assetMultiSelectManager.selectAssets(assets.map((asset) => toTimelineAsset(asset)))}
      />
      <ActionButton action={Actions.AddToAlbum} />
      {#if assetMultiSelectManager.isAllUserOwned}
        <FavoriteAction removeFavorite={assetMultiSelectManager.isAllFavorite} {onFavorite} />

        <ButtonContextMenu icon={mdiDotsVertical} title={$t('menu')}>
          <DownloadAction menuItem />
          <ChangeDate menuItem />
          <ChangeDescription menuItem />
          <ChangeLocation menuItem />
          <ActionMenuItem action={Actions.Archive} />
          <ActionMenuItem action={Actions.Unarchive} />
          <SetVisibilityAction menuItem {onVisibilitySet} />
          <ActionMenuItem action={Actions.Tag} />
          <DeleteAssets menuItem onAssetDelete={removeAssets} onUndoDelete={reload} />
        </ButtonContextMenu>
      {:else}
        <DownloadAction />
      {/if}
    </AssetSelectControlBar>
  {:else}
    <ControlAppBar title="Ratings" onClose={() => goto(previousRoute)} backIcon={mdiArrowLeft} />
  {/if}
</div>
