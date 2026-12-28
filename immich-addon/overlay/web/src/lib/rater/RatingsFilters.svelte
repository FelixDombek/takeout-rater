<script lang="ts">
  import Combobox from '#lib/components/shared-components/Combobox.svelte';
  import SearchCameraSection from '#lib/components/shared-components/search-bar/SearchCameraSection.svelte';
  import SearchDateSection from '#lib/components/shared-components/search-bar/SearchDateSection.svelte';
  import SearchDisplaySection from '#lib/components/shared-components/search-bar/SearchDisplaySection.svelte';
  import SearchLocationSection from '#lib/components/shared-components/search-bar/SearchLocationSection.svelte';
  import SearchMediaSection from '#lib/components/shared-components/search-bar/SearchMediaSection.svelte';
  import SearchPeopleSection from '#lib/components/shared-components/search-bar/SearchPeopleSection.svelte';
  import SearchRatingsSection from '#lib/components/shared-components/search-bar/SearchRatingsSection.svelte';
  import SearchTagsSection from '#lib/components/shared-components/search-bar/SearchTagsSection.svelte';
  import {
    getSearchDatePreset,
    getSearchDateTitle,
    getSearchMediaTitle,
    getSearchPlacesTitle,
  } from '#lib/components/shared-components/search-bar/search-bar-utils.ts';
  import { authManager } from '#lib/managers/auth-manager.svelte.ts';
  import { searchManager } from '#lib/managers/search-manager.svelte.ts';
  import FilterSection from '#lib/rater/FilterSection.svelte';
  import ScoreFields from '#lib/rater/ScoreFields.svelte';
  import type { RaterMetric } from '#lib/rater/api.ts';
  import { emptyForm, type RatingsForm } from '#lib/rater/search.ts';
  import type { AlbumResponseDto } from '@immich/sdk';
  import { Button, Input } from '@immich/ui';
  import {
    mdiAccount,
    mdiCalendarBlank,
    mdiCamera,
    mdiFileOutline,
    mdiImage,
    mdiImageAlbum,
    mdiMapMarker,
    mdiTagMultiple,
    mdiTune,
  } from '@mdi/js';
  import { t } from 'svelte-i18n';

  type Props = {
    metrics: RaterMetric[];
    albums: AlbumResponseDto[];
    form: RatingsForm;
  };

  let { metrics, albums, form = $bindable() }: Props = $props();

  const albumOptions = $derived(
    albums.map(({ id, albumName }) => ({ id, label: albumName || $t('unnamed_album'), value: id })),
  );

  const search = $derived(searchManager.filter);
  let peopleTitle = $state<string>();
  let tagsTitle = $state<string>();

  const selected = (value: string | undefined) => albumOptions.find((option) => option.value === value);

  const displayTitle = $derived(
    [
      search.display.isFavorite && $t('favorites'),
      search.display.isArchive && $t('archive'),
      search.display.isNotInAlbum && $t('not_in_any_album'),
      search.rating && '★'.repeat(search.rating),
    ]
      .filter(Boolean)
      .join(', '),
  );

  const clear = () => {
    searchManager.reset();
    peopleTitle = tagsTitle = undefined;
    form = emptyForm(metrics);
  };
</script>

<ScoreFields {metrics} ranges={form.ranges} orders={form.orders} />

<FilterSection title={$t('people')} icon={mdiAccount} summary={peopleTitle}>
  <SearchPeopleSection bind:title={peopleTitle} parentPromise={undefined} />
</FilterSection>
<FilterSection
  title={$t('places')}
  icon={mdiMapMarker}
  summary={getSearchPlacesTitle(search.location.city, search.location.state, search.location.country)}
>
  <SearchLocationSection />
</FilterSection>
<FilterSection
  title={$t('date')}
  icon={mdiCalendarBlank}
  summary={getSearchDateTitle(
    getSearchDatePreset(search.date.takenAfter, search.date.takenBefore),
    search.date.takenAfter,
    search.date.takenBefore,
  )}
>
  <SearchDateSection />
</FilterSection>
<FilterSection title={$t('album')} icon={mdiImageAlbum} summary={selected(form.albumId)?.label}>
  <Combobox
    label={$t('album')}
    hideLabel
    defaultFirstOption
    options={albumOptions}
    selectedOption={selected(form.albumId)}
    placeholder={$t('search_albums')}
    onSelect={(option) => (form.albumId = option?.value)}
  />
</FilterSection>
{#if authManager.authenticated && authManager.preferences.tags.enabled}
  <FilterSection title={$t('tags')} icon={mdiTagMultiple} summary={tagsTitle}>
    <SearchTagsSection bind:title={tagsTitle} parentPromise={undefined} />
  </FilterSection>
{/if}
<FilterSection title={$t('media')} icon={mdiImage} summary={getSearchMediaTitle(search.mediaType)}>
  <SearchMediaSection />
</FilterSection>
<FilterSection
  title={$t('camera')}
  icon={mdiCamera}
  summary={[search.camera.make, search.camera.model].filter(Boolean).join(' ')}
>
  <SearchCameraSection />
</FilterSection>
<FilterSection title={$t('file_name_text')} icon={mdiFileOutline} summary={form.fileName}>
  <Input bind:value={form.fileName} aria-label={$t('file_name_text')} placeholder="Part of the file name" />
</FilterSection>
<FilterSection title={$t('display_options')} icon={mdiTune} summary={displayTitle}>
  <SearchDisplaySection />
  {#if authManager.authenticated && authManager.preferences.ratings.enabled}
    <SearchRatingsSection />
  {/if}
</FilterSection>

<div class="border-t border-light-200 pt-3 dark:border-dark-600">
  <Button size="small" shape="round" variant="outline" color="secondary" onclick={clear}>{$t('clear_all')}</Button>
</div>
